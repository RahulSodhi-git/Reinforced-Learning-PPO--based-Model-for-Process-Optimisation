"""
Minimal EST control math for RL.

From C# we intentionally keep only:
    1. ComputeESTTpw equation
    2. EST ramp up/down limiter
    3. EST max clamp

Everything else belongs either to the learned press simulator or to RL.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PIDParams:
    Ppw: float = 2.0
    Ipw: float = 0.01
    Dpw: float = 15.0


@dataclass
class ESTControlSettings:
    p_min: float = 1.0
    p_max: float = 5.0
    i_min: float = 0.01
    i_max: float = 0.5
    d_min: float = 1.0
    d_max: float = 15.0
    est_min: float = 160.0
    est_max: float = 205.0
    ramp_up_per_step: float = 6.0   # faster EST rise (was 3.0)
    ramp_down_per_step: float | None = 6.0   # faster EST cut (was 3.0) — react fast, avoid overshoot
    nestc: float = 3.0
    delta_est_t_pw: float = 0.0
    ppw_tol: float = 0.0
    pwtt_tol: float = 1.5
    stabilization_minutes: int = 3


def clamp_pid(params: PIDParams, settings: ESTControlSettings) -> PIDParams:
    return PIDParams(
        Ppw=float(np.clip(params.Ppw, settings.p_min, settings.p_max)),
        Ipw=float(np.clip(params.Ipw, settings.i_min, settings.i_max)),
        Dpw=float(np.clip(params.Dpw, settings.d_min, settings.d_max)),
    )


def slope_ref_from_adtt(adtt: float) -> float:
    if adtt <= -20.0:
        return 2.0
    if adtt <= -10.0:
        return 1.2
    if adtt <= -5.0:
        return 0.7
    if adtt < 0.0:
        return 0.4
    return -0.5


def compute_est_target(
    pt100t: float,
    pwtt: float,
    sadtt: float,
    dpt100t: float,
    params: PIDParams,
    settings: ESTControlSettings,
) -> float:
    """
    Minimal translation of C# ComputeESTTpw.

    Dpw replaces the C# hardcoded 15:
        Dpw * (DPT100Tpw - SlopeRefpw)
    """
    params = clamp_pid(params, settings)
    adtt = pt100t - pwtt
    slope_ref = slope_ref_from_adtt(adtt)
    derivative = params.Dpw * (dpt100t - slope_ref)

    if adtt < -2.0:
        est = pwtt - (params.Ppw * adtt + params.Ipw * sadtt + derivative) + settings.nestc
    else:
        est = (pwtt + settings.delta_est_t_pw) - (
            (params.Ppw + settings.ppw_tol) * adtt + params.Ipw * sadtt + derivative
        ) + settings.nestc

    return float(np.clip(est, settings.est_min, settings.est_max))


def ramp_est(actual_est: float, target_est: float, settings: ESTControlSettings) -> float:
    """
    Minimal C# ComputeESTpwRamp behavior.

    Ramp up is limited by +3 C per step by default.
    Ramp down is immediate unless ramp_down_per_step is set.
    """
    actual_est = float(actual_est)
    target_est = float(np.clip(target_est, settings.est_min, settings.est_max))

    if target_est >= actual_est:
        new_est = actual_est + min(settings.ramp_up_per_step, target_est - actual_est)
    else:
        if settings.ramp_down_per_step is None:
            new_est = target_est
        else:
            new_est = actual_est - min(settings.ramp_down_per_step, actual_est - target_est)

    if abs(new_est - target_est) <= 0.5:
        new_est = target_est

    return round(float(np.clip(new_est, settings.est_min, settings.est_max)), 3)


def zone_safe_est_limit(pt100t: float, pwtt: float, settings: ESTControlSettings) -> float:
    """
    Soft safety guide for RL, not from C#.

    It prevents the learned policy from keeping 205 C boost too deep into
    prewarming where a real press would overshoot.
    """
    adtt = pt100t - pwtt
    if adtt <= -10.0:
        return settings.est_max
    if adtt <= -2.0:
        return 190.0
    if adtt <= 0.0:
        return 180.0
    return min(settings.est_max, pwtt + 8.0)


def in_ready_band(pt100t: float, pwtt: float, settings: ESTControlSettings) -> bool:
    return pwtt <= pt100t <= pwtt + settings.pwtt_tol