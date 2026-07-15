"""
rl_env.py  —  PreWarming RL Environment  v6  (band tightened to PWTT+1.0)
==========================================================================

v6 change vs v5 — ONE line only:
  Stability band tightened from [PWTT-0.5, PWTT+1.5] to [PWTT-0.5, PWTT+1.0]
  (BAND_HIGH: 1.5 -> 1.0). This band is the target the model learns to reach
  and hold — during prewarming (reach it, hold 3 min -> done) AND afterwards
  when called in the ReadyToOpen hold. Everything else is byte-identical to v5:
  zones, pulse/hump, EST=PWTT+x equation, PID masking, termination, and every
  reward term are UNCHANGED.

── v5 notes (unchanged) ──────────────────────────────────────────────────
Two structural fixes vs v4:

BUG 1 — reward paid for the wrong thing.
  v4 ended the episode the moment the press reached the band (success -> done).
  That made "park just below the band for 250 steps" score higher than
  "enter the band" (entering stopped the reward stream). The optimizer
  correctly learned to camp below the band. 500k steps would only perfect it.
  FIX: fixed horizon, no early termination either way. Reward = time spent IN
  the band, minus overshoot, minus a tiny cost for loitering below. The unique
  maximum is now "get in early, stay in" — exactly the real objective.

BUG 2 — action[3] meant two different things depending on hidden state.
  v4 switched action[3] between "pulse offset" and "stabilise level X" based on
  latch flags that were NOT in the observation. Same observation -> different
  effect -> unlearnable.
  FIX: action[3] has ONE meaning every step — a single offset on the live PID:
        EST = clip( PID_base(P,I,D) + a3 * EST_OFFSET , est_min, est_max )
  a3 = 0  -> run the PID as-is (sane default: the press climbs to the band)
  a3 = +1 -> push EST up   (pulse harder)
  a3 = -1 -> pull EST down  (below PWTT — for a responsive press that overshoots)
  No mode switch. P/I/D stay live. Below-PWTT is reachable. Nothing hidden.

UNIVERSAL: the policy never sees press identity or a,b,c. It reads the 16
features and adapts. The thermal model (simulator_core) is the only
press-specific part — that is the digital twin, not the controller.
"""

from __future__ import annotations
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gymnasium as gym
from gymnasium import spaces

from pid_logic import ESTControlSettings, PIDParams, compute_est_target, in_ready_band, ramp_est
from simulator_core import PressThermalSimulator

# ─────────────────────────── constants ──────────────────────────────────────
CSV_PATH   = HERE / "combined_prewarming_dataset.csv"
MODEL_PATH = HERE / "thermal_models.pkl"

# PID gain bounds — read from settings so env clamp and PID clamp never drift.
_S = ESTControlSettings()
PPW_MIN, PPW_MAX = _S.p_min, _S.p_max
IPW_MIN, IPW_MAX = _S.i_min, _S.i_max
DPW_MIN, DPW_MAX = _S.d_min, _S.d_max

OBSERVE_STEPS = 2       # baseline gauge window (mild starts). Very cold -> longer, see below.
EST_STEP      = 5.0     # stepped hold-observe descent: EST drops in chunks, holds between

def observe_steps_for(adtt_start: float) -> int:
    """Gauge window scales with how cold the mold is at the start.
    WARM/HOLD (start ADTT >= -10): 0 -> no time to waste watching, react and come
    down now. COLD (< -10): 2 min, stretching to 5 the colder it is, so the model
    watches the rise before committing to a peak. Keyed on start ADTT."""
    a = -adtt_start                       # how far below target at the start
    if a < 10:   return 0                 # WARM / HOLD -> no observe, react now
    if a >= 90:  return 5
    if a >= 60:  return 4
    if a >= 30:  return 3
    return 2
EST_OFFSET    = 20.0    # (legacy) wide trim used only in the FAR zone
READY_HOLD    = 3       # consecutive in-band minutes that end prewarming (3-5 range)
SMOOTH_K      = 0.04    # single EST-movement penalty (was double-counted) -> steady valve
W_CLIMB       = 0.10    # reward per C/min of climb when below band -> heat hard when far
W_CLOSE_EST   = 0.10    # penalty per C of EST-above-(PWTT+8), scaled by closeness to band
W_STUCK       = 0.10    # penalty per consecutive minute stuck OUT of band (grows -> keep correcting)
W_RECOVER     = 0.30    # reward per C of distance CLOSED toward the band when stuck below it
RL_ENV_VERSION = "v13-band-pwtt-plus-1.0"   # on-disk marker: print to verify build
GAP_NEAR      = 10.0    # EST-above-PT cushion AT the band (far ceiling = est_max -> tall peak)
PEAK_END_FAR  = -15.0   # very-cold starts: descent begins here (early, long runway)
PEAK_END_NEAR = -6.0    # normal/near starts: window stays open until here (so it CAN peak)
PEAK_FRAC     = 0.45    # window-close ADTT = start_adtt * this, clamped to [FAR, NEAR]

def peak_end_for(start_adtt: float) -> float:
    """Where the peak window closes, scaled to the start distance.
    Very cold (start ADTT very negative) -> -15 (descend early). Normal cold
    (start ~ -12..-20) -> ~-6 so the window stays OPEN long enough to actually
    peak. Always leaves >= 6C of descent runway before the band."""
    return float(np.clip(start_adtt * PEAK_FRAC, PEAK_END_FAR, PEAK_END_NEAR))

# Stabilise zone (ADTT >= -2): EST = PWTT + x, with x chosen by the model.
# a3 in [-1,1] -> x in [X_HOLD - X_SPAN, X_HOLD + X_SPAN]. No high EST possible here.
X_HOLD = 3.0
X_SPAN = 2.0            # x in [1, 5] -> EST in [PWTT+1, PWTT+5]

EST_SMOOTH = 0.35       # output low-pass: new = prev + 0.35*(target-prev). Protects valve.
W_SMOOTH   = 0.03       # reward penalty per C of EST change -> policy learns steady EST

BAND_LOW  = -0.5        # band = [PWTT-0.5, PWTT+1.0]   (v6: HIGH tightened 1.5 -> 1.0)
BAND_HIGH =  1.0
MAX_STEPS = 250         # FIXED horizon — every episode runs exactly this long

ALPHA     = 0.85        # dT/dt smoothing
N_REPEATS = 10


def est_schedule_target(adtt: float, pwtt: float, est_pid: float,
                        a3: float, settings: ESTControlSettings,
                        prev_est: float | None = None,
                        peak_end: float = PEAK_END_FAR) -> float:
    """
    Universal EST envelope (pre-ramp). Single source of truth for env + dashboard.

    The SHAPE is physics that holds for EVERY press (you must shed heat before
    the band or you overshoot). The model decides everything INSIDE the shape —
    how hard to push, how fast to descend, what hold point x — and adapts it per
    press from the reaction features. No press name, no coefficients.

      FAR      (ADTT < -10): EST = PID + a3*wide.  May reach 205, but can't camp:
                             as ADTT rises the ceiling below forces it down.
      APPROACH (-10..-2)   : ceiling ramps 205 -> PWTT+5, so EST MUST come down.
                             base = min(PID, ceiling); model trims within it.
                             PID stays live -> Ppw/Ipw/Dpw still matter (RL tunes).
      STABILISE(>= -2)     : EST = PWTT + x, x = 1..5 chosen by the model (a3).
                             High EST is unreachable this close -> easy stabilise.

    If prev_est is given, the target is low-pass filtered (EMA) so the command
    cannot jitter step-to-step -> protects the valve from thrash.
    """
    if adtt < -10.0:
        base, trim, ceil = est_pid, EST_OFFSET, settings.est_max
    elif adtt < -2.0:
        frac = (abs(adtt) - 2.0) / 8.0                 # 1.0 at -10 -> 0.0 at -2
        ceil = (pwtt + 5.0) + frac * (settings.est_max - (pwtt + 5.0))
        base = min(est_pid, ceil)
        trim = 6.0 + frac * 8.0
    else:
        x = X_HOLD + a3 * X_SPAN                        # x in [1, 5]
        base, trim, ceil = pwtt + x, 0.0, pwtt + 8.0
    est_target = base + a3 * trim
    # Distance-scaled ceiling. FAR -> ceiling is est_max so a tall peak CAN form
    # (no dragging EST below PWTT when the mold is freezing). As it nears the band
    # the ceiling squeezes down to PT+GAP_NEAR so high EST can't survive to overshoot.
    # far_frac = 1 at ADTT <= -15  ->  0 at the band.
    far_frac    = min(1.0, max(0.0, (-adtt) / (-peak_end)))
    gap_ceiling = far_frac * settings.est_max + (1.0 - far_frac) * ((pwtt + adtt) + GAP_NEAR)
    est_target = float(np.clip(est_target, settings.est_min,
                               min(settings.est_max, ceil, gap_ceiling)))
    # ── SINGLE HUMP: smooth rise while far, smooth one-way GLIDE down ─────────
    # FAR (rising): EMA-smooth climb to the peak.
    # Past the peak window (ADTT >= peak_end): one-way DOWN only — and it glides
    # straight down to PWTT+x (no stepped hold-and-drop). The descent and the
    # stabilise settle both use the same smooth EMA, so once the model peaks in
    # the window it just eases cleanly into the band.
    if prev_est is not None:
        if adtt >= peak_end:
            est_target = min(est_target, prev_est)              # never rise past the window
        est_target = prev_est + EST_SMOOTH * (est_target - prev_est)  # smooth glide / climb
    # HARD GUARANTEE: while still below the band (heating), EST ADDS heat, so it
    # must sit ABOVE PWTT — never below it (catches any cold-mould edge case).
    if adtt < -2.0:
        est_target = max(est_target, pwtt + 1.0)
    return est_target


class PreWarmingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        csv_path:     str | Path    = CSV_PATH,
        model_path:   str | Path    = MODEL_PATH,
        n_repeats:    int           = N_REPEATS,
        seed:         Optional[int] = None,
        episode_type: str           = "ALL",
    ):
        super().__init__()

        self.episode_type = episode_type.upper()
        assert self.episode_type in ("ALL","COLD","WARM","HOLD"), \
            f"episode_type must be ALL/COLD/WARM/HOLD, got {episode_type!r}"

        self.sim       = PressThermalSimulator(model_path)
        self.seq_len   = self.sim.seq_len
        self.settings  = ESTControlSettings()
        self.n_repeats = n_repeats
        self.rng       = np.random.default_rng(seed)
        self.episodes  = self._build_episode_list(Path(csv_path))

        N_FEAT = 18   # +2 reaction features (gain, avg rate since start)
        self.observation_space = spaces.Box(
            low=-100.0, high=500.0,
            shape=(self.seq_len, N_FEAT), dtype=np.float32)

        # 4 actions: ΔPpw, ΔIpw, ΔDpw, est_offset (single consistent meaning)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        self._reset_count   = 0
        self.press          = ""
        self.episode_df     = pd.DataFrame()
        self.step_idx       = 0
        self.pt100t         = 0.0
        self.pwtt           = 0.0
        self.est_sp         = 0.0
        self._prev_est_sp   = 0.0
        self.ppw            = 2.0
        self.ipw            = 0.01
        self.dpw            = 15.0
        self.sadtt          = 0.0
        self.dpt100t        = 0.0
        self.prev_pt100t    = 0.0
        self._obs_window    : np.ndarray  = np.zeros((self.seq_len,16), dtype=np.float32)
        self._history_df    : pd.DataFrame = pd.DataFrame()
        self.steps_to_band  : Optional[int] = None
        self.steps_in_band  = 0
        self.consec_in_band = 0
        self.consec_out_band = 0
        self._prev_below_gap = 0.0
        self.max_overshoot  = 0.0
        self.real_steps_to_band: Optional[int] = None
        self._ep_type       = ""
        self._ep_num        = 0

    # ─────────────────────────── episode list ───────────────────────────────
    def _build_episode_list(self, csv_path: Path) -> list[dict]:
        df = pd.read_csv(csv_path)
        df = df.sort_values(["Press","Time_in_secs"]).reset_index(drop=True)
        episodes: list[dict] = []
        by_type : dict[str,int] = {}
        by_press: dict[str,int] = {}

        for press in ["CUY2D","CUY3G"]:
            sub    = df[df["Press"]==press].copy().reset_index(drop=True)
            is_pw  = sub["PT100_State_Name"].eq("PreWarming_Running")
            starts = is_pw & ~is_pw.shift(fill_value=False)
            sub["cycle_id"] = starts.cumsum()
            ep_num = 0

            for cid, cyc in sub[is_pw].groupby("cycle_id"):
                cyc   = cyc.copy().reset_index(drop=True)
                if len(cyc) < 2: continue
                t0    = float(cyc["PT100T"].iloc[0])
                tend  = float(cyc["PT100T"].iloc[-1])
                pwtt_ = float(cyc["PWTT"].iloc[0])
                adtt_ = t0 - pwtt_
                if tend - t0 < -1.0 and len(cyc) >= 3: continue
                if adtt_ > 0.0: continue

                ep_num += 1
                ep_type = ("COLD" if adtt_<-10.0
                           else ("WARM" if adtt_<-2.0 else "HOLD"))
                if self.episode_type != "ALL" and ep_type != self.episode_type:
                    continue

                real_stb = next(
                    (j for j,pt in enumerate(cyc["PT100T"].values)
                     if pwtt_+BAND_LOW <= pt <= pwtt_+BAND_HIGH), None)
                ctx_start = max(0, int(cyc.index[0]) - self.seq_len)
                ctx_df    = sub.iloc[ctx_start:int(cyc.index[0])].copy()

                by_type[ep_type]  = by_type.get(ep_type,0) + 1
                by_press[press]   = by_press.get(press,0) + 1
                episodes.append({
                    "press": press, "ep_num": ep_num, "ep_type": ep_type,
                    "pw_df": cyc, "ctx_df": ctx_df,
                    "t_start": round(t0,2), "pwtt": round(pwtt_,2),
                    "adtt": round(adtt_,2), "n_steps": len(cyc),
                    "real_steps_to_band": real_stb,
                })

        total = len(episodes)
        avg   = sum(e["n_steps"] for e in episodes) // max(total,1)

        # ── Mix BOTH presses randomly (no curriculum bias) ───────────────────
        # Without this, all CUY2D episodes run first, then all CUY3G — the policy
        # would see one press's behaviour first and the other later. Shuffling
        # interleaves them so it learns both presses' uncertainty together, not
        # one-then-the-other. Each episode still simulates on ITS OWN press's
        # thermal twin (predict_next_pt100t(press)) — shuffling changes only the
        # ORDER the policy sees them, never which twin runs. Seeded from the env
        # seed for reproducibility.
        import random as _random
        try:
            _shuf_seed = int(self.rng.integers(0, 2**31 - 1))
        except Exception:
            _shuf_seed = 0
        _random.Random(_shuf_seed).shuffle(episodes)

        print(f"\n  [{self.episode_type}] Curriculum: {total} eps × {N_REPEATS} × ~{avg} steps  (SHUFFLED: both presses mixed)")
        print(f"  CUY2D:{by_press.get('CUY2D',0)}  CUY3G:{by_press.get('CUY3G',0)}")
        print(f"  COLD:{by_type.get('COLD',0)}  WARM:{by_type.get('WARM',0)}  HOLD:{by_type.get('HOLD',0)}\n")
        return episodes

    # ─────────────────────────── helpers ────────────────────────────────────
    def _current_episode(self) -> dict:
        return self.episodes[(self._reset_count // self.n_repeats) % len(self.episodes)]

    def _make_obs_row(self) -> np.ndarray:
        heat_gap = self.est_sp - self.pt100t
        adtt_obs = self.pt100t - self.pwtt

        if heat_gap > 1.0 and self.dpt100t > 0.0:
            self._resp_sum   += self.dpt100t / heat_gap
            self._resp_count += 1
        run_responsiveness = (self._resp_sum / self._resp_count
                              if self._resp_count > 0 else 0.0)
        self._peak_dtdt = max(self._peak_dtdt, self.dpt100t)
        progress_norm = min(1.0, self.step_idx / self._typical_duration)

        # ── Universal reaction signature (anchored to minute 0) ──────────────
        # Lets the model tell a fast press from a slow one with no press name:
        #   total_gain  = how many C risen since the run began
        #   avg_rate    = total_gain / minutes  -> overall C/min responsiveness
        total_gain = self.pt100t - self._first_pt100t
        avg_rate   = total_gain / max(self.step_idx, 1)

        return np.array([
            self.pt100t, self.pwtt, self.est_sp,       # 1-3
            adtt_obs, heat_gap, self.dpt100t,          # 4-6
            self.ppw, self.ipw, self.dpw,              # 7-9
            1.0 if adtt_obs < -10.0 else 0.0,          # 10 zone_far
            1.0 if -10.0 <= adtt_obs < -2.0 else 0.0,  # 11 zone_approach
            1.0 if -2.0 <= adtt_obs < BAND_LOW else 0.0, # 12 zone_near
            1.0 if adtt_obs >= BAND_LOW else 0.0,      # 13 zone_inband
            run_responsiveness,                         # 14 responsiveness
            self._peak_dtdt,                            # 15 peak heating rate
            progress_norm,                              # 16 prewarming progress
            total_gain,                                 # 17 gain since start
            avg_rate,                                   # 18 avg C/min since start
        ], dtype=np.float32)

    def _append_history(self):
        row = {
            "Time_in_secs": float(self.step_idx*60), "Press": self.press,
            "PT100_State_Name": "PreWarming_Running",
            "PT100T": self.pt100t, "PWTT": self.pwtt,
            "EST_Setpoint": self.est_sp, "EST_Actual": self.est_sp,
            "ADTT": self.pt100t-self.pwtt, "Ppw": self.ppw, "Ipw": self.ipw,
            "Ppw_offset": 3.0, "DeltaESTT": 3.0,
            "DeltaPWTT_Tol": 1.5, "DeltaPWTT_Prestretching": 2.0,
        }
        self._history_df = pd.concat(
            [self._history_df, pd.DataFrame([row])], ignore_index=True)
        if len(self._history_df) > self.seq_len:
            self._history_df = self._history_df.iloc[-self.seq_len:].reset_index(drop=True)

    # ─────────────────────────── reset ──────────────────────────────────────
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        ep         = self._current_episode()
        repeat_num = (self._reset_count % self.n_repeats) + 1
        ep_idx_now = self._reset_count // self.n_repeats
        self._reset_count += 1

        self.press      = ep["press"]
        self._ep_type   = ep["ep_type"]
        self._ep_num    = ep["ep_num"]
        self.episode_df = ep["pw_df"].copy().reset_index(drop=True)
        self.real_steps_to_band = ep["real_steps_to_band"]

        self.step_idx       = 0
        self.pwtt           = ep["pwtt"]
        self.pt100t         = ep["t_start"]
        self.prev_pt100t    = self.pt100t
        self.est_sp         = float(self.episode_df["EST_Setpoint"].iloc[0])
        self._prev_est_sp   = self.est_sp
        self.sadtt          = 0.0
        self.dpt100t        = 0.0
        self.steps_to_band      = None
        self.steps_in_band      = 0
        self.consec_in_band     = 0
        self.consec_out_band    = 0
        self._prev_below_gap    = 0.0
        self.max_overshoot      = 0.0
        self._resp_sum          = 0.0
        self._resp_count        = 0
        self._peak_dtdt         = 0.0
        self._typical_duration  = 80.0
        self._first_pt100t      = float(self.pt100t)   # anchor for gain/avg-rate
        self.observe_steps      = observe_steps_for(self.pt100t - self.pwtt)  # cold -> longer
        self.peak_end           = peak_end_for(self.pt100t - self.pwtt)        # window-close ADTT

        self.ppw = float(np.clip(
            float(self.episode_df["Ppw"].iloc[0]) + self.rng.normal(0,0.3),
            PPW_MIN, PPW_MAX))
        self.ipw = float(np.clip(
            float(self.episode_df["Ipw"].iloc[0]) + self.rng.normal(0,0.002),
            IPW_MIN, IPW_MAX))
        self.dpw = float(np.clip(15.0 + self.rng.normal(0,1.0), DPW_MIN, DPW_MAX))

        ctx = ep["ctx_df"]
        if not ctx.empty:
            needed = ["Time_in_secs","Press","PT100_State_Name",
                      "PT100T","PWTT","EST_Setpoint","Ppw","Ipw"]
            self._history_df = ctx[[c for c in needed if c in ctx.columns]].copy()
            for col, default in [
                ("EST_Actual","EST_Setpoint"),("ADTT",None),
                ("Ppw_offset",3.0),("DeltaESTT",3.0),
                ("DeltaPWTT_Tol",1.5),("DeltaPWTT_Prestretching",2.0)]:
                if col not in self._history_df.columns:
                    if default is None:
                        self._history_df[col] = (self._history_df["PT100T"]
                                                 - self._history_df["PWTT"])
                    elif isinstance(default,str):
                        self._history_df[col] = self._history_df[default]
                    else:
                        self._history_df[col] = default
        else:
            self._history_df = pd.DataFrame()

        self._append_history()
        first_obs = self._make_obs_row()
        self._obs_window = np.tile(first_obs,(self.seq_len,1)).astype(np.float32)

        return self._obs_window.copy(), {
            "press": self.press, "ep_num": self._ep_num,
            "ep_type": self._ep_type, "pwtt": self.pwtt,
            "t_start": self.pt100t, "adtt": self.pt100t-self.pwtt,
            "repeat": repeat_num, "ep_idx": ep_idx_now,
        }

    # ─────────────────────────── step ───────────────────────────────────────
    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32)
        adtt   = self.pt100t - self.pwtt

        # ── 1. PID gain deltas (zone masked, unchanged) ─────────────────────
        _dp = float(action[0]) * 0.5
        _di = float(action[1]) * 0.05
        _dd = float(action[2]) * 1.0
        if adtt < -2.0:
            _di = 0.0
        elif adtt < BAND_LOW:
            _dp = 0.0
        else:
            _dp = 0.0; _di = 0.0
        self.ppw = float(np.clip(self.ppw + _dp, PPW_MIN, PPW_MAX))
        self.ipw = float(np.clip(self.ipw + _di, IPW_MIN, IPW_MAX))
        self.dpw = float(np.clip(self.dpw + _dd, DPW_MIN, DPW_MAX))

        # ── 2. Smoothed derivative ───────────────────────────────────────────
        raw_dpt      = self.pt100t - self.prev_pt100t
        self.dpt100t = (raw_dpt if self.step_idx == 0
                        else float(ALPHA*self.dpt100t + (1.0-ALPHA)*raw_dpt))
        self.prev_pt100t = self.pt100t

        # ── 3. SADTT (integral term feed) ───────────────────────────────────
        if adtt < -10.0:
            self.sadtt = 0.0
        elif adtt < -2.0:
            self.sadtt += adtt
        self.sadtt = float(np.clip(self.sadtt, -50.0, 50.0))

        # ── 4. EST — gain-scheduled by ADTT, fine-tuned by the model ────────
        # ONE consistent rule everywhere: EST = base + a3*trim, clamped by a
        # ceiling that DESCENDS as the press approaches the band. The zone is
        # read from ADTT (an observed feature), so a3's effect is always known
        # to the policy -> learnable. The schedule encodes your physics:
        #   FAR      (ADTT < -10): heat hard, full authority.
        #   APPROACH (-10..-2)   : ceiling ramps 205 -> PWTT+5, so EST MUST
        #                          come down before the band. PID stays live
        #                          here, so Ppw/Ipw/Dpw still matter (RL tunes).
        #   STABILISE(>= -2)     : EST = PWTT + x, x is the model's choice.
        #                          No high EST is reachable near the target.
        self._prev_est_sp = self.est_sp
        a3 = float(action[3])
        if self.step_idx < self.observe_steps:
            est_target = self.est_sp                    # OBSERVE — watch dT/dt
            phase = "OBSERVE"
        else:
            est_pid = compute_est_target(
                self.pt100t, self.pwtt, self.sadtt, self.dpt100t,
                PIDParams(self.ppw, self.ipw, self.dpw), self.settings)
            est_target = est_schedule_target(adtt, self.pwtt, est_pid, a3,
                                             self.settings, prev_est=self._prev_est_sp,
                                             peak_end=self.peak_end)
            phase = ("FAR" if adtt < -10.0 else "APPROACH" if adtt < -2.0 else "STABILISE")
        self.est_sp = ramp_est(self.est_sp, est_target, self.settings)
        level       = round(self.est_sp - self.pwtt, 2)

        # ── 5. Simulate next PT100T ──────────────────────────────────────────
        self._append_history()
        self.pt100t  = self.sim.predict_next_pt100t(
            self._history_df, self.press, est_setpoint=self.est_sp)
        self.step_idx += 1

        # ── 6. Tracking ──────────────────────────────────────────────────────
        in_band   = (self.pwtt + BAND_LOW <= self.pt100t <= self.pwtt + BAND_HIGH)
        overshoot = max(0.0, self.pt100t - (self.pwtt + BAND_HIGH))
        if in_band and self.steps_to_band is None:
            self.steps_to_band = self.step_idx
        if in_band:
            self.steps_in_band  += 1
            self.consec_in_band += 1
            self.consec_out_band = 0
        else:
            self.consec_in_band  = 0
            self.consec_out_band += 1
        if overshoot > self.max_overshoot:
            self.max_overshoot = overshoot

        # ── 7. Observation update ────────────────────────────────────────────
        self._obs_window = np.roll(self._obs_window, -1, axis=0)
        self._obs_window[-1] = self._make_obs_row()

        # ── 8. Reward — heat hard while far, ease before the band ───────────
        #   in band   : +1.0
        #   over band : -0.5 per C of overshoot
        #   below band: -0.1 loiter cost + reward for CLIMB SPEED (heat hard far)
        if in_band:
            reward = 1.0
        elif overshoot > 0.0:
            reward = -0.5 * overshoot
        else:
            reward = -0.1 + W_CLIMB * max(0.0, self.dpt100t)

        # ── STUCK-OUT-OF-BAND penalty (the fix) ─────────────────────────────
        # BUG seen in logs: the segment parked ABOVE the band (e.g. ADTT +2.4)
        # and stayed flat for many minutes; the model froze EST because nothing
        # was moving. "Flat" is only good when IN the band — flat-but-out-of-band
        # means it stopped correcting in the wrong place. So the longer it sits
        # out of band, the bigger the penalty -> the model must keep pushing EST
        # (down if above, up if below) until it is actually IN the band. Being
        # in band zeroes the counter, so a clean hold pays and a stuck hold hurts.
        if not in_band:
            reward -= W_STUCK * self.consec_out_band

        # ── CLOSE-THE-GAP reward (stuck-below-band recovery) ────────────────
        # Also seen in logs: segment stuck BELOW the band with EST flat — it just
        # sat there instead of nudging EST up to climb back in. Here we reward
        # REDUCING the distance to the band each minute (and penalise growing it).
        # This teaches the model to keep gently pushing EST up until it re-enters.
        # Because overshoot is still punished above, the model learns the RIGHT
        # size of push per press on its own: a small nudge on a sensitive press,
        # a bigger one on a sluggish press — exactly the gentle-vs-strong judgement.
        below_gap = max(0.0, (self.pwtt + BAND_LOW) - self.pt100t)   # how far BELOW band, 0 if not below
        if below_gap > 0.0 or self._prev_below_gap > 0.0:
            closed = self._prev_below_gap - below_gap    # >0 = moved toward band this minute
            reward += W_RECOVER * closed                 # reward progress, penalise backsliding
        self._prev_below_gap = below_gap

        # Anticipation: if the CURRENT rise predicts sailing past the band,
        # penalise now — before it actually overshoots. Coast distance scales
        # with this press's momentum (dT/dt), so the model learns press-specific
        # "cut EST early" timing on its own. This is what balances the climb
        # reward: heat hard far, but ease the moment overshoot is coming.
        predicted = self.pt100t + max(0.0, self.dpt100t) * 3.0
        predicted_over = predicted - (self.pwtt + BAND_HIGH)
        if self.pt100t < (self.pwtt + BAND_HIGH) and predicted_over > 0.0:
            reward -= 0.5 * predicted_over

        # Closeness-scaled high-EST penalty — the ONE signal for both mistakes
        # you flagged: "peaking late" and "holding the peak too long" are the same
        # thing (high EST that survives until the press is near the band). Far out
        # (ADTT <= -10) high EST is FREE (that's the peak window). As ADTT climbs
        # to 0, every degree of EST above PWTT+8 gets steadily more expensive, so
        # the model must bring EST down in time -> single early hump, no late peak.
        closeness   = min(1.0, max(0.0, (adtt - self.peak_end) / (-self.peak_end)))  # 0 at window -> 1 at band
        est_excess  = max(0.0, self.est_sp - (self.pwtt + 8.0))  # PWTT+x hold is free
        reward     -= W_CLOSE_EST * est_excess * closeness

        # Smoothness: ONE penalty per C of EST movement -> steady valve, no chatter.
        reward -= SMOOTH_K * abs(self.est_sp - self._prev_est_sp)

        # ── 9. Termination — RUN FULL HORIZON (practice the hold) ───────────
        #   The episode NO LONGER ends at 3 in-band minutes. After the model
        #   reaches the band it KEEPS RUNNING to MAX_STEPS, so it practices
        #   HOLDING in the band for the rest of the time — the same skill it
        #   needs when it is called in the ReadyToOpen hold. Reaching "ready"
        #   (3 consecutive in-band minutes) is still credited ONCE with the +5
        #   bonus (so it still values getting in fast and cleanly), but that no
        #   longer stops the episode.
        #   Reward each in-band minute is still +1.0 and overshoot still costs,
        #   so the unique best strategy is: get in fast, then hold cleanly for
        #   the whole horizon (drift/overshoot loses reward -> learns to hold).
        terminated = False                          # never end early — full hold practice
        truncated  = self.step_idx >= MAX_STEPS
        done_reason = ""
        if self.consec_in_band == READY_HOLD:       # first minute we reach "ready"
            reward += 5.0                            # one-time bonus for reaching ready
        if truncated:
            done_reason = ("held" if self.steps_in_band > 0 else "no_band")
            if self.steps_to_band is None:
                reward -= 2.0                        # never reached band at all

        return self._obs_window.copy(), reward, terminated, truncated, {
            "press":              self.press,
            "ep_num":             self._ep_num,
            "ep_type":            self._ep_type,
            "step_idx":           self.step_idx,
            "PT100T":             self.pt100t,
            "PWTT":               self.pwtt,
            "EST_Setpoint":       self.est_sp,
            "ADTT":               adtt,
            "sadtt":              self.sadtt,
            "heat_gap":           self.est_sp - self.pt100t,
            "Ppw":                self.ppw,
            "Ipw":                self.ipw,
            "Dpw":                self.dpw,
            "blend":              (0.0 if phase == "OBSERVE" else 0.5),
            "level":              level,
            "phase":              phase,
            "dpt100t":            self.dpt100t,
            "in_band":            float(in_band),
            "overshoot":          overshoot,
            "steps_to_band":      self.steps_to_band,
            "steps_in_band":      self.steps_in_band,
            "consec_in_band":     self.consec_in_band,
            "max_overshoot":      self.max_overshoot,
            "real_steps_to_band": self.real_steps_to_band,
            "done_reason":        done_reason,
            "stuck_above":        False,
        }