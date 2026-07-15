"""
Pre-Warming Suite Dashboard + Simulator — 4 pages
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import pickle
import csv
import time

from pid_logic import ESTControlSettings, PIDParams, compute_est_target, in_ready_band, ramp_est
from rl_env import est_schedule_target, observe_steps_for, peak_end_for, OBSERVE_STEPS as V5_OBSERVE
from simulator_core import PressThermalSimulator

# ─────────────────────────── constants ──────────────────────────────────────
CSV_PATH           = ROOT / "combined_prewarming_dataset.csv"
THERMAL_MODEL_PATH = ROOT / "thermal_models.pkl"
RL_MODELS = {
    "COLD": (ROOT / "ppo_cold.zip",  ROOT / "ppo_cold_norm.pkl"),
    "WARM": (ROOT / "ppo_warm.zip",  ROOT / "ppo_warm_norm.pkl"),
    "HOLD": (ROOT / "ppo_hold.zip",  ROOT / "ppo_hold_norm.pkl"),
}
RL_MODEL_PATH = ROOT / "ppo_cold.zip"
LOG_DIR = ROOT / "training_logs"

ZONE_COLORS = {
    "FAR":      "#4e9af1",
    "APPROACH": "#f4a324",
    "CLOSE":    "#3ecf8e",
    "ABOVE":    "#e05252",
}

# ─────────────────────────── loaders ─────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df = df.sort_values(["Press", "Time_in_secs"]).reset_index(drop=True)
    rows = []
    for press, g in df.groupby("Press", sort=False):
        g = g.copy().reset_index(drop=True)
        is_pw  = g["PT100_State_Name"].eq("PreWarming_Running")
        starts = is_pw & ~is_pw.shift(fill_value=False)
        g["prewarming_cycle"] = starts.cumsum()
        g.loc[~is_pw, "prewarming_cycle"] = np.nan
        # time in minutes from cycle start
        g["cycle_min"] = np.nan
        for cid, cyc in g.dropna(subset=["prewarming_cycle"]).groupby("prewarming_cycle"):
            t0 = float(cyc["Time_in_secs"].iloc[0])
            g.loc[cyc.index, "cycle_min"] = (cyc["Time_in_secs"].astype(float) - t0) / 60.0
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


@st.cache_data(show_spinner=False)
def build_cycle_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for press, g in df.groupby("Press"):
        pw = g.dropna(subset=["prewarming_cycle"])
        for cid, cyc in pw.groupby("prewarming_cycle"):
            if len(cyc) < 4:
                continue
            rows.append({
                "Press":          press,
                "Cycle":          int(cid),
                "Duration (min)": len(cyc),
                "Start PT100T":   round(cyc["PT100T"].iloc[0], 2),
                "PWTT":           round(cyc["PWTT"].iloc[0], 2),
                "Initial ADTT":   round(cyc["PT100T"].iloc[0] - cyc["PWTT"].iloc[0], 2),
                "Final ADTT":     round(cyc["PT100T"].iloc[-1] - cyc["PWTT"].iloc[-1], 2),
                "Ppw":            round(cyc["Ppw"].iloc[0], 3),
                "Ipw":            round(cyc["Ipw"].iloc[0], 4),
            })
    return pd.DataFrame(rows)


@st.cache_resource(show_spinner=False)
def load_simulator() -> PressThermalSimulator:
    return PressThermalSimulator(THERMAL_MODEL_PATH)


class RLPolicy:
    """
    Wraps the trained PPO network together with its VecNormalize stats.

    During training every observation was rescaled by VecNormalize before the
    network saw it. The rescaling recipe (mean + variance of each input) lives
    in ppo_cold_norm.pkl. Here we apply that exact same recipe to each
    observation before predict(), so the network sees inputs on the scale it
    was trained on — the same thing that will happen on the real machine.
    """
    def __init__(self, model, norm):
        self.model = model
        self.norm  = norm

    def predict(self, obs, deterministic=True):
        if self.norm is not None:
            mean, var = self.norm["mean"], self.norm["var"]
            obs = (obs - mean) / np.sqrt(var + self.norm["eps"])
            obs = np.clip(obs, -self.norm["clip"], self.norm["clip"]).astype(np.float32)
        return self.model.predict(obs, deterministic=deterministic)


@st.cache_resource(show_spinner=False)
def load_rl_model() -> dict:
    """
    Loads all three specialist policies.
    Returns {"COLD": RLPolicy|None, "WARM": RLPolicy|None, "HOLD": RLPolicy|None}
    Warnings shown in sidebar for any missing or failed policy.
    """
    from stable_baselines3 import PPO
    policies = {}
    for name, (zip_path, pkl_path) in RL_MODELS.items():

        # ── Model file missing ────────────────────────────────────
        if not zip_path.exists():
            policies[name] = None
            continue

        # ── Load model ────────────────────────────────────────────
        try:
            model = PPO.load(str(zip_path))
        except Exception as e:
            st.sidebar.warning(f"[RL] {name} policy failed to load: {e}")
            policies[name] = None
            continue

        # ── Load normalisation stats ──────────────────────────────
        # norm=None means observations are NOT normalised — model will
        # receive raw values and output garbage. Always warn if missing.
        norm = None
        if pkl_path.exists():
            try:
                with open(pkl_path, "rb") as f:
                    vn = pickle.load(f)
                norm = {
                    "mean": np.asarray(vn.obs_rms.mean, dtype=np.float32),
                    "var":  np.asarray(vn.obs_rms.var,  dtype=np.float32),
                    "eps":  float(vn.epsilon),
                    "clip": float(vn.clip_obs),
                }
            except Exception as e:
                st.sidebar.warning(f"[RL] {name} norm stats failed: {e}")
        else:
            st.sidebar.warning(
                f"[RL] {name}: {pkl_path.name} not found — "
                f"observations will NOT be normalised. Results unreliable.")

        policies[name] = RLPolicy(model, norm)

    return policies


def select_policy(policies: dict, starting_adtt: float):
    if starting_adtt < -10.0:
        order = ["COLD", "WARM", "HOLD"]
    elif starting_adtt < -2.0:
        order = ["WARM", "COLD", "HOLD"]
    else:
        order = ["HOLD", "WARM", "COLD"]
    for name in order:
        if policies.get(name) is not None:
            return policies[name], name
    return None, "none"

# ─────────────────────────── helpers ─────────────────────────────────────────
def get_prewarming_cycles(df_press: pd.DataFrame):
    out = []
    for cid, cyc in df_press.dropna(subset=["prewarming_cycle"]).groupby("prewarming_cycle"):
        if len(cyc) < 4:
            continue
        label = (
            f"Cycle {int(cid)}  |  {len(cyc)} min  |  "
            f"start {cyc['PT100T'].iloc[0]:.1f} °C  →  PWTT {cyc['PWTT'].iloc[0]:.1f} °C"
        )
        out.append((label, int(cid)))
    return out


def adtt_zone(adtt: float) -> str:
    if adtt < -10:  return "FAR"
    if adtt < -2:   return "APPROACH"
    if adtt < 0:    return "CLOSE"
    return "ABOVE"


def simulate_rl(policies, sim: PressThermalSimulator,
                df_press: pd.DataFrame, press: str, cycle_id: int,
                max_minutes: int, post_band_minutes: int) -> pd.DataFrame:
    cycle    = df_press[df_press["prewarming_cycle"].eq(cycle_id)].copy().reset_index(drop=True)
    start    = cycle.iloc[0]
    settings = ESTControlSettings()

    pt100t  = float(start["PT100T"])
    pwtt    = float(start["PWTT"])
    est     = float(start["EST_Setpoint"])
    ppw     = float(start.get("Ppw", 2.0))
    ipw     = float(start.get("Ipw", 0.01))
    dpw     = 15.0
    sadtt   = 0.0
    dadtt   = 0.0
    prev_pt = pt100t
    band_counter  = 0
    first_stable  = None
    starting_adtt = pt100t - pwtt
    obs_win       = observe_steps_for(starting_adtt)   # cold -> longer gauge
    sim_peak_end  = peak_end_for(starting_adtt)        # window-close ADTT, scaled to start
    rl_model, policy_name = select_policy(policies, starting_adtt)

    obs_window    = np.zeros((20, 18), dtype=np.float32)
    history = cycle.head(1).copy()
    rows    = []
    _first_pt = float(pt100t)   # anchor for gain / avg-rate features
    # Seed entire window with starting state so RL knows where it begins
    _adtt0 = pt100t - pwtt
    _hg0   = est - pt100t
    _zf = 1.0 if _adtt0 < -10.0 else 0.0
    _za = 1.0 if -10.0 <= _adtt0 < -2.0 else 0.0
    _zn = 1.0 if -2.0 <= _adtt0 < -0.5 else 0.0
    _zi = 1.0 if _adtt0 >= -0.5 else 0.0
    _seed = np.array([pt100t, pwtt, est, _adtt0, _hg0, 0.0,
                      ppw, ipw, dpw, _zf, _za, _zn, _zi,
                      0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)   # 18 features
    obs_window[:] = _seed
    # Thermal-inertia accumulators (built from prewarming start)
    _resp_sum = 0.0; _resp_count = 0; _peak_dtdt = 0.0; _typical_dur = 80.0

    PPW_MIN, PPW_MAX = 1.0, 5.0
    IPW_MIN, IPW_MAX = 0.01, 0.5
    DPW_MIN, DPW_MAX = 1.0, 20.0
    ALPHA = 0.85

    for step in range(max_minutes):
        adtt     = pt100t - pwtt
        gradient = pt100t - prev_pt
        dadtt    = gradient if step == 0 else ALPHA * dadtt + (1 - ALPHA) * gradient

        if -10.0 <= adtt < -2.0: sadtt += adtt   # APPROACH accumulates
        elif adtt < -10.0:       sadtt = 0.0     # FAR resets
        sadtt = float(np.clip(sadtt, -50.0, 50.0))

        heat_gap = est - pt100t
        BAND_LOW = -0.5
        zone_far      = 1.0 if adtt < -10.0 else 0.0
        zone_approach = 1.0 if -10.0 <= adtt < -2.0 else 0.0
        zone_near     = 1.0 if -2.0 <= adtt < BAND_LOW else 0.0
        zone_inband   = 1.0 if adtt >= BAND_LOW else 0.0
        # update inertia accumulators
        if heat_gap > 1.0 and dadtt > 0.0:
            _resp_sum += dadtt / heat_gap; _resp_count += 1
        _run_resp = _resp_sum / _resp_count if _resp_count > 0 else 0.0
        _peak_dtdt = max(_peak_dtdt, dadtt)
        _prog = min(1.0, step / _typical_dur)
        _gain = pt100t - _first_pt
        _rate = _gain / max(step, 1)
        obs_row  = np.array([pt100t, pwtt, est, adtt, heat_gap, dadtt,
                              ppw, ipw, dpw,
                              zone_far, zone_approach, zone_near, zone_inband,
                              _run_resp, _peak_dtdt, _prog, _gain, _rate],
                             dtype=np.float32)
        obs_window = np.roll(obs_window, -1, axis=0)
        obs_window[19] = obs_row

        action, _ = rl_model.predict(obs_window, deterministic=True)
        action = np.asarray(action, dtype=np.float32)

        dp = float(action[0]) * 0.5
        di = float(action[1]) * 0.05
        dd = float(action[2]) * 1.0

        # Zone masking — matches rl_env exactly
        BAND_LOW = -0.5
        if adtt < -10.0:
            # FAR: P+D, I frozen
            di = 0.0
        elif adtt < -2.0:
            # APPROACH: P+D, I frozen
            di = 0.0
        elif adtt < BAND_LOW:
            # NEAR: I+D, P frozen
            dp = 0.0
        else:
            # IN BAND: D only, P+I frozen
            dp = 0.0
            di = 0.0

        ppw = float(np.clip(ppw + dp, PPW_MIN, PPW_MAX))
        ipw = float(np.clip(ipw + di, IPW_MIN, IPW_MAX))
        dpw = float(np.clip(dpw + dd, DPW_MIN, DPW_MAX))

        # ── v5 EST — gain-scheduled, shared with rl_env.py ───────────────
        a3 = float(action[3])
        if step < obs_win:
            est = ramp_est(est, est, settings)
            blend = 0.0; level = round(est - pwtt, 2)
        else:
            est_pid = compute_est_target(pt100t, pwtt, sadtt, dadtt,
                                         PIDParams(ppw, ipw, dpw), settings)
            est_target = est_schedule_target(adtt, pwtt, est_pid, a3, settings, prev_est=est, peak_end=sim_peak_end)
            est = ramp_est(est, est_target, settings)
            blend = 0.0 if adtt < -2.0 else 1.0
            level = round(est - pwtt, 2)

        prev_pt = pt100t
        pt100t  = sim.predict_next_pt100t(history, press, est_setpoint=est)
        heat_gap = est - prev_pt
        if heat_gap > 10.0 and (pt100t - prev_pt) < 0.0:
            pt100t = prev_pt + heat_gap / 30.0

        if in_ready_band(pt100t, pwtt, settings):
            band_counter += 1
        else:
            band_counter = 0

        row_h = history.iloc[-1].copy()
        row_h["Time_in_secs"] = float(row_h["Time_in_secs"]) + 60.0
        row_h["PT100T"] = pt100t; row_h["EST_Setpoint"] = est
        row_h["ADTT"] = pt100t - pwtt; row_h["Ppw"] = ppw; row_h["Ipw"] = ipw
        history = pd.concat([history, pd.DataFrame([row_h])], ignore_index=True)
        if len(history) > 20:
            history = history.iloc[-20:].reset_index(drop=True)

        new_adtt = pt100t - pwtt
        rows.append({
            "time_min":     step + 1,
            "PT100T":       pt100t,
            "PWTT":         pwtt,
            "EST_Setpoint": est,
            "ADTT":         new_adtt,
            "Zone":         adtt_zone(new_adtt),
            "Ppw":          ppw,
            "Ipw":          ipw,
            "Dpw":          dpw,
            "blend":        round(blend, 2),
            "level":        round(level, 1),
            "dT_dt":        round(dadtt, 2),
            "agg_far":      1.0 if adtt < -10.0 else 0.0,
            "agg_approach": 1.0 if -10.0 <= adtt < -2.0 else 0.0,
            "agg_close":    1.0 if -2.0 <= adtt < -0.5 else 0.0,
            "band_counter": band_counter,
        })

        if band_counter >= settings.stabilization_minutes and first_stable is None:
            first_stable = step + 1
        if first_stable is not None and (step + 1) >= first_stable + post_band_minutes:
            break

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════
def page_dashboard(df: pd.DataFrame, summary: pd.DataFrame):
    st.header("Overview Dashboard")

    # KPI row — dataset-level
    n_presses = df["Press"].nunique()
    n_cycles  = summary.shape[0]

    k1, k2 = st.columns(2)
    k1.metric("Presses",           n_presses)
    k2.metric("Prewarming Cycles", n_cycles)

    st.divider()

    # Cycle selector
    press_sel = st.selectbox("Select press", sorted(df["Press"].dropna().unique()), key="dash_press")
    df_p  = df[df["Press"].eq(press_sel)]
    pw_df = df_p.dropna(subset=["prewarming_cycle"])
    cycles_list = get_prewarming_cycles(df_p)
    if not cycles_list:
        st.warning("No prewarming cycles found for this press.")
        return

    cycle_labels = [x[0] for x in cycles_list]
    cycle_sel_label = st.selectbox("Select prewarming cycle", cycle_labels, key="dash_cycle")
    cycle_sel_id    = dict(cycles_list)[cycle_sel_label]
    cyc_df = pw_df[pw_df["prewarming_cycle"].eq(cycle_sel_id)].copy().reset_index(drop=True)
    cyc_df["t_min"] = np.arange(len(cyc_df))

    # Compute gradient
    cyc_df["gradient"] = cyc_df["PT100T"].diff().fillna(0.0)

    # ── KPIs for the selected cycle ──
    cyc_adtt   = cyc_df["PT100T"] - cyc_df["PWTT"]
    total_dur  = len(cyc_df)                       # 1 row == 1 minute
    start_pt   = float(cyc_df["PT100T"].iloc[0])
    pwtt_tgt   = float(cyc_df["PWTT"].iloc[0])
    final_adtt = float(cyc_adtt.iloc[-1])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total pre-warming duration", f"{total_dur} min")
    c2.metric("Start PT100T",               f"{start_pt:.1f} °C")
    c3.metric("Target (PWTT)",              f"{pwtt_tgt:.1f} °C")
    c4.metric("Final ADTT",                 f"{final_adtt:.2f} °C")

    # ── Time spent in each of the 4 ADTT zones (1 row == 1 minute) ──
    zone_min = cyc_adtt.apply(adtt_zone).value_counts()
    z1, z2, z3, z4 = st.columns(4)
    z1.metric("FAR (< −10 °C)",        f"{int(zone_min.get('FAR', 0))} min")
    z2.metric("APPROACH (−10…−2 °C)",  f"{int(zone_min.get('APPROACH', 0))} min")
    z3.metric("CLOSE (−2…0 °C)",       f"{int(zone_min.get('CLOSE', 0))} min")
    z4.metric("ABOVE (≥ 0 °C)",        f"{int(zone_min.get('ABOVE', 0))} min")

    st.divider()

    # ── Graph 1: EST / PT100T / PWTT vs time ──
    st.subheader("Graph 1 — Temperature Overview")
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=cyc_df["t_min"], y=cyc_df["EST_Setpoint"],
        name="EST Setpoint", mode="lines",
        line=dict(color="#f4a324", width=2)
    ))
    fig1.add_trace(go.Scatter(
        x=cyc_df["t_min"], y=cyc_df["PT100T"],
        name="PT100T", mode="lines+markers",
        line=dict(color="#4e9af1", width=2), marker=dict(size=3)
    ))
    fig1.add_trace(go.Scatter(
        x=cyc_df["t_min"], y=cyc_df["PWTT"],
        name="PWTT", mode="lines",
        line=dict(color="#e05252", dash="dot", width=1.5)
    ))
    # Ready band shading
    pwtt_v = float(cyc_df["PWTT"].iloc[0])
    x_all  = list(cyc_df["t_min"])
    fig1.add_trace(go.Scatter(
        x=x_all + x_all[::-1],
        y=[pwtt_v + 1.5] * len(x_all) + [pwtt_v] * len(x_all),
        fill="toself", fillcolor="rgba(62,207,142,0.15)",
        line=dict(width=0), name="Ready band"
    ))
    fig1.update_layout(
        height=380, xaxis_title="Time (minutes)",
        yaxis_title="Temperature (°C)",
        legend=dict(orientation="h"), margin=dict(t=10, b=30)
    )
    st.plotly_chart(fig1, use_container_width=True)

    # ── Graph 2: Gradient (only until PT100T reaches PWTT) ──
    st.subheader("Graph 2 — Heating Rate (°C/min)")
    # Cut off at the first point where PT100T meets/exceeds PWTT (ADTT >= 0);
    # past that the heating-rate-to-target is no longer meaningful.
    reached = cyc_adtt[cyc_adtt >= 0]
    if not reached.empty:
        cut_idx = int(reached.index[0])
        g2_df = cyc_df.iloc[: cut_idx + 1]
    else:
        g2_df = cyc_df

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=g2_df["t_min"], y=g2_df["gradient"],
        name="Gradient", mode="lines+markers",
        line=dict(color="#9b59b6", width=2), marker=dict(size=3)
    ))
    fig2.add_hline(y=0, line_dash="dot", line_color="#aaa", line_width=1)
    fig2.update_layout(
        height=260, xaxis_title="Time (minutes)",
        yaxis_title="°C / min",
        legend=dict(orientation="h"), margin=dict(t=10, b=30)
    )
    st.plotly_chart(fig2, use_container_width=True)

    # ── Graph 3: ADTT (PT100T − PWTT) profile for the entire cycle ──
    st.subheader("Graph 3 — ADTT (PT100T − PWTT)")
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=cyc_df["t_min"], y=cyc_adtt,
        name="ADTT", mode="lines+markers",
        line=dict(color="#e05252", width=2), marker=dict(size=3)
    ))
    fig3.add_hline(y=0, line_dash="dot", line_color="#3ecf8e", line_width=1.5,
                   annotation_text="PWTT (ADTT = 0)", annotation_position="top left")
    fig3.add_hline(y=-0.5, line_dash="dash", line_color="#3ecf8e", line_width=1,
                   annotation_text="Band low", annotation_position="bottom right")
    fig3.add_hline(y=1.5,  line_dash="dash", line_color="#3ecf8e", line_width=1,
                   annotation_text="Band high", annotation_position="top right")
    fig3.update_layout(
        height=260, xaxis_title="Time (minutes)",
        yaxis_title="ADTT (°C)",
        legend=dict(orientation="h"), margin=dict(t=10, b=30)
    )
    st.plotly_chart(fig3, use_container_width=True)

    with st.expander("Cycle summary table"):
        st.dataframe(summary[summary["Press"] == press_sel], use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 2 — VIRTUAL PRESS SIMULATOR (cycle-based, no manual inputs)
# ═══════════════════════════════════════════════════════════════════════════
def page_virtual_press(df: pd.DataFrame, sim: PressThermalSimulator):
    st.header("Virtual Press Simulator")
    st.caption("Select a historical prewarming cycle. The Phase 1 thermal model replicates the PT100T curve.")

    # Cycle selector
    c1, c2 = st.columns([1, 3])
    with c1:
        press = st.selectbox("Press", sorted(df["Press"].dropna().unique()), key="vp_press")
    df_p    = df[df["Press"].eq(press)]
    choices = get_prewarming_cycles(df_p)
    if not choices:
        st.warning("No prewarming cycles found.")
        return
    with c2:
        label    = st.selectbox("Prewarming cycle", [x[0] for x in choices], key="vp_cycle")
        cycle_id = dict(choices)[label]

    cycle = df_p[df_p["prewarming_cycle"].eq(cycle_id)].copy().reset_index(drop=True)
    cycle["t_min"] = np.arange(len(cycle))

    # Run simulator on this cycle
    with st.spinner("Running thermal simulator…"):
        history_init = cycle.head(1).copy()
        est_seq = cycle["EST_Setpoint"].astype(float).iloc[1:].tolist()
        try:
            sim_result = sim.rollout_from_known_start(cycle, press)
            sim_result["t_min"] = np.arange(len(sim_result))
        except Exception as e:
            st.error(f"Simulator error: {e}")
            return

    # KPI boxes
    ppw_val  = round(float(cycle["Ppw"].iloc[0]),  3)
    ipw_val  = round(float(cycle["Ipw"].iloc[0]),  4)
    dpw_val  = 15.0
    est_last = round(float(cycle["EST_Setpoint"].iloc[-1]), 1)
    pt_last  = round(float(cycle["PT100T"].iloc[-1]), 1)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Ppw (recipe)", ppw_val)
    k2.metric("Ipw (recipe)", ipw_val)
    k3.metric("Dpw (default)", dpw_val)
    k4.metric("Final EST", f"{est_last} °C")
    k5.metric("Final PT100T", f"{pt_last} °C")

    st.divider()

    # Main chart: PWTT / Real PT100T / Simulated PT100T / EST
    st.subheader("Temperature: Real vs Thermal Model Simulation")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cycle["t_min"], y=cycle["PWTT"],
        name="PWTT", mode="lines",
        line=dict(color="#e05252", dash="dot", width=1.5)
    ))
    fig.add_trace(go.Scatter(
        x=cycle["t_min"], y=cycle["PT100T"],
        name="Real PT100T", mode="lines+markers",
        line=dict(color="#4e9af1", width=2), marker=dict(size=3)
    ))
    fig.add_trace(go.Scatter(
        x=sim_result["t_min"], y=sim_result["PT100T"],
        name="Simulated PT100T", mode="lines",
        line=dict(color="#3ecf8e", width=2, dash="dash")
    ))
    fig.add_trace(go.Scatter(
        x=cycle["t_min"], y=cycle["EST_Setpoint"],
        name="EST Setpoint", mode="lines",
        line=dict(color="#f4a324", width=1.5)
    ))
    # Ready band
    pwtt_v = float(cycle["PWTT"].iloc[0])
    x_all  = list(cycle["t_min"])
    fig.add_trace(go.Scatter(
        x=x_all + x_all[::-1],
        y=[pwtt_v + 1.5] * len(x_all) + [pwtt_v] * len(x_all),
        fill="toself", fillcolor="rgba(62,207,142,0.12)",
        line=dict(width=0), name="Ready band"
    ))
    fig.update_layout(
        height=420, xaxis_title="Time (minutes)",
        yaxis_title="Temperature (°C)",
        legend=dict(orientation="h"), margin=dict(t=10, b=30)
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Cycle data"):
        st.dataframe(cycle[["t_min", "PT100T", "EST_Setpoint", "PWTT", "ADTT", "Ppw", "Ipw"]],
                     use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 3 — RL ON HISTORICAL CYCLES
# ═══════════════════════════════════════════════════════════════════════════
def page_rl_history(df: pd.DataFrame, sim: PressThermalSimulator, rl_model):
    st.header("RL Results on Historical Prewarming")

    if not any(v is not None for v in rl_model.values()):
        st.warning("No trained RL policies found. Train first with `python train_rl.py --type ALL`.")
        return

    c1, c2, c3, c4 = st.columns([1, 3, 1, 1])
    with c1:
        press = st.selectbox("Press", sorted(df["Press"].dropna().unique()))
    df_p    = df[df["Press"].eq(press)]
    choices = get_prewarming_cycles(df_p)
    with c2:
        label    = st.selectbox("Prewarming cycle", [x[0] for x in choices])
        cycle_id = dict(choices)[label]
    with c3:
        max_min  = st.number_input("Max minutes", 5, 240, 120, 5)
    with c4:
        post_min = st.number_input("Post-band min", 0, 60, 15, 5)

    cycle = df_p[df_p["prewarming_cycle"].eq(cycle_id)].copy().reset_index(drop=True)
    cycle["time_min"] = (cycle["Time_in_secs"].astype(float)
                         - float(cycle["Time_in_secs"].iloc[0])) / 60.0

    with st.spinner("Running RL simulation…"):
        rl = simulate_rl(rl_model, sim, df_p, press, cycle_id,
                         int(max_min), int(post_min))


    settings = ESTControlSettings()

    # ── KPIs (page-1 style) in two sections: Original vs RL-optimised ──
    adtt_orig  = cycle["PT100T"] - cycle["PWTT"]
    adtt_rl    = rl["PT100T"]    - rl["PWTT"]
    zones_orig = adtt_orig.apply(adtt_zone).value_counts()
    zones_rl   = adtt_rl.apply(adtt_zone).value_counts()
    start_pt   = float(cycle["PT100T"].iloc[0])   # RL is initialised from same start

    st.markdown("#### Original Prewarming")
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Total pre-warming duration", f"{len(cycle)} min")
    o2.metric("Start PT100T",               f"{start_pt:.1f} °C")
    o3.metric("Target (PWTT)",              f"{float(cycle['PWTT'].iloc[0]):.1f} °C")
    o4.metric("Final ADTT",                 f"{float(adtt_orig.iloc[-1]):.2f} °C")
    oz1, oz2, oz3, oz4 = st.columns(4)
    oz1.metric("FAR (< −10 °C)",       f"{int(zones_orig.get('FAR', 0))} min")
    oz2.metric("APPROACH (−10…−2 °C)", f"{int(zones_orig.get('APPROACH', 0))} min")
    oz3.metric("CLOSE (−2…0 °C)",      f"{int(zones_orig.get('CLOSE', 0))} min")
    oz4.metric("ABOVE (≥ 0 °C)",       f"{int(zones_orig.get('ABOVE', 0))} min")

    st.markdown("#### RL-optimised Prewarming")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Total pre-warming duration", f"{len(rl)} min")
    r2.metric("Start PT100T",               f"{start_pt:.1f} °C")
    r3.metric("Target (PWTT)",              f"{float(rl['PWTT'].iloc[0]):.1f} °C")
    r4.metric("Final ADTT",                 f"{float(rl['ADTT'].iloc[-1]):.2f} °C")
    rz1, rz2, rz3, rz4 = st.columns(4)
    rz1.metric("FAR (< −10 °C)",       f"{int(zones_rl.get('FAR', 0))} min")
    rz2.metric("APPROACH (−10…−2 °C)", f"{int(zones_rl.get('APPROACH', 0))} min")
    rz3.metric("CLOSE (−2…0 °C)",      f"{int(zones_rl.get('CLOSE', 0))} min")
    rz4.metric("ABOVE (≥ 0 °C)",       f"{int(zones_rl.get('ABOVE', 0))} min")

    # ── Graph 1: Temperature comparison (unchanged) ──
    st.subheader("Temperature: Actual vs RL")
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=cycle["time_min"], y=cycle["PT100T"],
        name="Actual PT100T", mode="lines",
        line=dict(color="rgba(78,154,241,0.5)", width=2)
    ))
    fig1.add_trace(go.Scatter(
        x=rl["time_min"], y=rl["PT100T"],
        name="RL PT100T", mode="lines+markers",
        line=dict(color="#4e9af1", width=2), marker=dict(size=4)
    ))
    fig1.add_trace(go.Scatter(
        x=cycle["time_min"], y=cycle["EST_Setpoint"],
        name="Actual EST", mode="lines",
        line=dict(color="rgba(244,163,36,0.4)", dash="dash", shape="hv")
    ))
    fig1.add_trace(go.Scatter(
        x=rl["time_min"], y=rl["EST_Setpoint"],
        name="RL EST", mode="lines",
        line=dict(color="#f4a324", shape="hv")
    ))
    fig1.add_trace(go.Scatter(
        x=rl["time_min"], y=rl["PWTT"],
        name="PWTT", mode="lines",
        line=dict(color="#e05252", dash="dot")
    ))
    pwtt_val  = float(cycle["PWTT"].iloc[0])
    x_all     = list(rl["time_min"])
    fig1.add_trace(go.Scatter(
        x=x_all + x_all[::-1],
        y=[pwtt_val + settings.pwtt_tol] * len(x_all) + [pwtt_val] * len(x_all),
        fill="toself", fillcolor="rgba(62,207,142,0.12)",
        line=dict(width=0), name="Ready band"
    ))
    fig1.update_layout(height=420, xaxis_title="Minutes",
                       yaxis_title="°C", legend=dict(orientation="h"),
                       margin=dict(t=10, b=30))
    st.plotly_chart(fig1, use_container_width=True)

    # ── Graph 2: PID parameters ──
    st.subheader("PID Parameters over Time (RL-tuned)")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=rl["time_min"], y=rl["Ppw"],
        name="Ppw (P)", mode="lines+markers",
        line=dict(color="#4e9af1", width=2), marker=dict(size=4)))
    fig2.add_trace(go.Scatter(x=rl["time_min"], y=rl["Ipw"],
        name="Ipw (I)", mode="lines+markers",
        line=dict(color="#f4a324", width=2), marker=dict(size=4)))
    fig2.add_trace(go.Scatter(x=rl["time_min"], y=rl["Dpw"],
        name="Dpw (D)", mode="lines+markers",
        line=dict(color="#3ecf8e", width=2), marker=dict(size=4)))
    fig2.update_layout(height=280, xaxis_title="Minutes",
        yaxis_title="PID gain value",
        legend=dict(orientation="h"), margin=dict(t=10, b=30))
    st.plotly_chart(fig2, use_container_width=True)

    # ── Graph 2b: EST strategy — blend and level ──
    st.subheader("EST Strategy (RL-learned)")
    fig2b = go.Figure()
    fig2b.add_trace(go.Scatter(x=rl["time_min"], y=rl["blend"],
        name="Blend (0=PID, 1=Agent)", mode="lines+markers",
        line=dict(color="#e05252", width=2), marker=dict(size=4)))
    fig2b.add_trace(go.Scatter(x=rl["time_min"],
        y=rl["level"],
        name="Level (°C above PWTT)", mode="lines+markers",
        line=dict(color="#9b59b6", width=2, dash="dash"), marker=dict(size=4),
        yaxis="y2"))
    fig2b.add_trace(go.Scatter(x=rl["time_min"], y=rl["dT_dt"],
        name="dT/dt (°C/min)", mode="lines",
        line=dict(color="#888888", width=1, dash="dot"), yaxis="y2"))
    fig2b.update_layout(
        height=280, xaxis_title="Minutes",
        yaxis=dict(title="Blend [0-1]", range=[0,1.05]),
        yaxis2=dict(title="Level (°C) / dT/dt",
                    overlaying="y", side="right"),
        legend=dict(orientation="h"), margin=dict(t=10, b=30))
    st.plotly_chart(fig2b, use_container_width=True)

    # ── Graph 3: Heating rate °C/min — Original vs RL (truncated at PWTT) ──
    st.subheader("Heating Rate (°C/min) — Original vs RL")
    orig_grad = cycle["PT100T"].diff().fillna(0.0)
    rl_grad   = rl["PT100T"].diff().fillna(0.0)

    # Cut each line at the first point where PT100T reaches PWTT (ADTT >= 0);
    # past that the heating-rate-to-target is no longer meaningful.
    reached_o = adtt_orig[adtt_orig >= 0]
    co = int(reached_o.index[0]) if not reached_o.empty else len(cycle) - 1
    reached_r = adtt_rl[adtt_rl >= 0]
    cr = int(reached_r.index[0]) if not reached_r.empty else len(rl) - 1

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=cycle["time_min"].iloc[: co + 1], y=orig_grad.iloc[: co + 1],
        name="Original °C/min", mode="lines+markers",
        line=dict(color="rgba(155,89,182,0.45)", width=2), marker=dict(size=3)
    ))
    fig3.add_trace(go.Scatter(
        x=rl["time_min"].iloc[: cr + 1], y=rl_grad.iloc[: cr + 1],
        name="RL °C/min", mode="lines+markers",
        line=dict(color="#9b59b6", width=2), marker=dict(size=3)
    ))
    fig3.add_hline(y=0, line_dash="dot", line_color="#aaa", line_width=1)
    fig3.update_layout(
        height=300, xaxis_title="Time (minutes)",
        yaxis_title="°C / min",
        legend=dict(orientation="h"), margin=dict(t=10, b=30)
    )
    st.plotly_chart(fig3, use_container_width=True)

    with st.expander("RL step-by-step data"):
        st.dataframe(rl, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 4 — RL SIMULATOR (free parameters)
# ═══════════════════════════════════════════════════════════════════════════
def page_rl_simulator(sim: PressThermalSimulator, rl_model):
    st.header("RL Simulator — Free Parameters")
    st.caption("Set your own starting conditions. The RL policy controls PID; the thermal model simulates PT100T.")

    if not any(v is not None for v in rl_model.values()):
        st.warning("No trained RL policies found. Train first with `python train_rl.py --type ALL`.")
        return

    presses  = sim.available_presses()
    settings = ESTControlSettings()

    c1, c2, c3 = st.columns(3)
    with c1:
        press   = st.selectbox("Press", presses, key="rl_sim_press")
        pt100t  = st.number_input("Initial PT100T (°C)", value=155.0, step=0.5, key="rl_sim_pt")
        pwtt    = st.number_input("PWTT (°C)", value=170.0, step=0.5, key="rl_sim_pwtt")
    with c2:
        est_ini  = st.number_input("Initial EST Setpoint", value=175.0, step=0.5, key="rl_sim_est")
        max_min  = st.number_input("Max minutes", 5, 240, 120, 5, key="rl_sim_max")
        post_min = st.number_input("Post-band minutes", 0, 60, 15, 5, key="rl_sim_post")
    with c3:
        p_init = st.number_input("Initial Ppw", 1.0, 5.0,  2.0,  0.1)
        i_init = st.number_input("Initial Ipw", 0.01, 0.5, 0.01, 0.01)
        d_init = st.number_input("Initial Dpw", 1.0, 20.0, 15.0, 0.5)

    if not st.button("▶  Run RL Simulation", type="primary", use_container_width=True):
        st.info("Set parameters and click Run RL Simulation.")
        return

    # Select correct specialist AFTER button — pt100t/pwtt guaranteed defined
    starting_adtt_p4 = float(pt100t) - float(pwtt)
    selected_policy, policy_name_p4 = select_policy(rl_model, starting_adtt_p4)
    if selected_policy is None:
        st.warning("No matching policy available for this starting condition.")
        return

    obs_window  = np.zeros((20, 18), dtype=np.float32)
    cur_pt      = float(pt100t)
    cur_est     = float(est_ini)
    cur_pwtt    = float(pwtt)
    prev_pt     = cur_pt
    _first_pt   = cur_pt
    ppw, ipw, dpw = p_init, i_init, d_init
    sadtt       = 0.0
    dadtt       = 0.0
    band_ctr    = 0
    first_stable = None
    rows        = []
    # Seed obs window with starting state
    _a0 = cur_pt - cur_pwtt
    _h0 = cur_est - cur_pt
    _s = np.array([cur_pt, cur_pwtt, cur_est, _a0, _h0, 0.0,
                   ppw, ipw, dpw,
                   1.0 if _a0 < -10.0 else 0.0,
                   1.0 if -10.0 <= _a0 < -2.0 else 0.0,
                   1.0 if -2.0 <= _a0 < -0.5 else 0.0,
                   1.0 if _a0 >= -0.5 else 0.0,
                   0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)   # 18 features
    obs_window[:] = _s
    obs_win = observe_steps_for(_a0)   # cold -> longer gauge
    sim_peak_end = peak_end_for(_a0)   # window-close ADTT, scaled to start
    _resp_sum = 0.0; _resp_count = 0; _peak_dtdt = 0.0; _typical_dur = 80.0
    ALPHA       = 0.85
    PPW_MIN, PPW_MAX = 1.0, 5.0
    IPW_MIN, IPW_MAX = 0.01, 0.5
    DPW_MIN, DPW_MAX = 1.0, 20.0

    history = pd.DataFrame([{
        "Time_in_secs": 0.0, "Press": press,
        "PT100_State_Name": "PreWarming_Running",
        "PT100T": cur_pt, "PWTT": cur_pwtt,
        "EST_Setpoint": cur_est, "EST_Actual": cur_est,
        "ADTT": cur_pt - cur_pwtt, "Ppw": p_init, "Ipw": i_init,
        "Ppw_offset": 3.0, "DeltaESTT": 3.0,
        "DeltaPWTT_Tol": 1.5, "DeltaPWTT_Prestretching": 2.0,
    }])

    with st.spinner("Simulating with RL policy…"):
        for step in range(int(max_min)):
            adtt     = cur_pt - cur_pwtt
            gradient = cur_pt - prev_pt
            dadtt    = gradient if step == 0 else ALPHA * dadtt + (1 - ALPHA) * gradient

            if -10.0 <= adtt < -2.0: sadtt += adtt
            elif adtt < -10.0:       sadtt = 0.0
            sadtt = float(np.clip(sadtt, -50.0, 50.0))

            BAND_LOW = -0.5
            heat_gap = cur_est - cur_pt
            _zf = 1.0 if adtt < -10.0 else 0.0
            _za = 1.0 if -10.0 <= adtt < -2.0 else 0.0
            _zn = 1.0 if -2.0 <= adtt < BAND_LOW else 0.0
            _zi = 1.0 if adtt >= BAND_LOW else 0.0
            if heat_gap > 1.0 and dadtt > 0.0:
                _resp_sum += dadtt / heat_gap; _resp_count += 1
            _run_resp = _resp_sum / _resp_count if _resp_count > 0 else 0.0
            _peak_dtdt = max(_peak_dtdt, dadtt)
            _prog = min(1.0, step / _typical_dur)
            _gain = cur_pt - _first_pt
            _rate = _gain / max(step, 1)
            obs_row  = np.array([cur_pt, cur_pwtt, cur_est, adtt, heat_gap, dadtt,
                                  ppw, ipw, dpw,
                                  _zf, _za, _zn, _zi,
                                  _run_resp, _peak_dtdt, _prog, _gain, _rate], dtype=np.float32)
            obs_window = np.roll(obs_window, -1, axis=0)
            obs_window[19] = obs_row

            action, _ = selected_policy.predict(obs_window, deterministic=True)
            action = np.asarray(action, dtype=np.float32)

            dp = float(action[0]) * 0.5
            di = float(action[1]) * 0.05
            dd = float(action[2]) * 1.0

            # Zone masking — matches rl_env
            agg_far = agg_app = agg_close = 0.0
            if adtt < -10.0:
                di = 0.0; agg_far = 1.0
            elif adtt < -2.0:
                di = 0.0; agg_app = 1.0
            elif adtt < BAND_LOW:
                dp = 0.0; agg_close = 1.0
            else:
                dp = 0.0; di = 0.0

            ppw = float(np.clip(ppw + dp, PPW_MIN, PPW_MAX))
            ipw = float(np.clip(ipw + di, IPW_MIN, IPW_MAX))
            dpw = float(np.clip(dpw + dd, DPW_MIN, DPW_MAX))

            # ── v5 EST — gain-scheduled, shared with rl_env.py ───────────
            a3 = float(action[3])
            if step < obs_win:
                new_est = ramp_est(cur_est, cur_est, settings)
                blend = 0.0; level = round(cur_est - cur_pwtt, 2)
            else:
                est_pid = compute_est_target(cur_pt, cur_pwtt, sadtt, dadtt,
                                             PIDParams(ppw, ipw, dpw), settings)
                est_target = est_schedule_target(adtt, cur_pwtt, est_pid, a3, settings, prev_est=cur_est, peak_end=sim_peak_end)
                new_est = ramp_est(cur_est, est_target, settings)
                blend = 0.0 if adtt < -2.0 else 1.0
                level = round(new_est - cur_pwtt, 2)
            prev_pt    = cur_pt
            cur_est    = new_est
            next_pt    = sim.predict_next_pt100t(history, press, est_setpoint=cur_est)
            heat_gap   = cur_est - cur_pt
            if heat_gap > 10.0 and (next_pt - cur_pt) < 0.0:
                next_pt = cur_pt + heat_gap / 30.0
            cur_pt = next_pt

            if in_ready_band(cur_pt, cur_pwtt, settings):
                band_ctr += 1
            else:
                band_ctr = 0

            row_h = history.iloc[-1].copy()
            row_h["Time_in_secs"] += 60.0
            row_h["PT100T"] = cur_pt; row_h["EST_Setpoint"] = cur_est
            row_h["ADTT"] = cur_pt - cur_pwtt; row_h["Ppw"] = ppw; row_h["Ipw"] = ipw
            history = pd.concat([history, pd.DataFrame([row_h])], ignore_index=True)

            new_adtt = cur_pt - cur_pwtt
            rows.append({
                "minute":       step + 1,
                "PT100T":       cur_pt,
                "PWTT":         cur_pwtt,
                "EST_Setpoint": cur_est,
                "ADTT":         new_adtt,
                "Zone":         adtt_zone(new_adtt),
                "Ppw":          ppw,
                "Ipw":          ipw,
                "Dpw":          dpw,
                "blend":        round(blend, 2),
                "level":        round(level, 1),
                "dT_dt":        round(dadtt, 2),
                "agg_far":      agg_far,
                "agg_approach": agg_app,
                "agg_close":    agg_close,
                "band_counter": band_ctr,
            })

            if band_ctr >= settings.stabilization_minutes and first_stable is None:
                first_stable = step + 1
            if first_stable is not None and (step + 1) >= first_stable + int(post_min):
                break

    result = pd.DataFrame(rows)
    final_adtt = float(result["ADTT"].iloc[-1])
    max_os     = max(0.0, float(result["ADTT"].max()) - settings.pwtt_tol)
    ready_rows = result[result["band_counter"] >= settings.stabilization_minutes]
    ready_min  = int(ready_rows["minute"].iloc[0]) if not ready_rows.empty else None

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Steps simulated", len(result))
    m2.metric("Final ADTT",      f"{final_adtt:.2f} °C")
    m3.metric("Max overshoot",   f"{max_os:.2f} °C")
    m4.metric("Ready minute",    ready_min if ready_min else "—")

    # Temperature chart
    st.subheader("Temperature Trajectory (RL-controlled)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=result["minute"], y=result["PT100T"],
                             name="PT100T (RL)", mode="lines+markers",
                             line=dict(color="#4e9af1", width=2), marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=result["minute"], y=result["EST_Setpoint"],
                             name="EST Setpoint", mode="lines",
                             line=dict(color="#f4a324", width=1.5, shape="hv")))
    fig.add_trace(go.Scatter(x=result["minute"], y=result["PWTT"],
                             name="PWTT", mode="lines",
                             line=dict(color="#e05252", dash="dot")))
    x_all = list(result["minute"])
    fig.add_trace(go.Scatter(
        x=x_all + x_all[::-1],
        y=[cur_pwtt + settings.pwtt_tol] * len(x_all) + [cur_pwtt] * len(x_all),
        fill="toself", fillcolor="rgba(62,207,142,0.12)",
        line=dict(width=0), name="Ready band"
    ))
    fig.update_layout(height=420, xaxis_title="Minutes", yaxis_title="°C",
                      legend=dict(orientation="h"), margin=dict(t=10, b=30))
    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns(2)

    # PID curves + EST strategy
    with col_a:
        st.subheader("PID Parameters (RL-tuned)")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=result["minute"], y=result["Ppw"],
                                  name="Ppw (P)", mode="lines+markers",
                                  line=dict(color="#4e9af1", width=2), marker=dict(size=4)))
        fig2.add_trace(go.Scatter(x=result["minute"], y=result["Ipw"],
                                  name="Ipw (I)", mode="lines+markers",
                                  line=dict(color="#f4a324", width=2), marker=dict(size=4)))
        fig2.add_trace(go.Scatter(x=result["minute"], y=result["Dpw"],
                                  name="Dpw (D)", mode="lines+markers",
                                  line=dict(color="#3ecf8e", width=2), marker=dict(size=4)))
        fig2.update_layout(height=240, xaxis_title="Minutes",
                           yaxis_title="PID gain value",
                           legend=dict(orientation="h"), margin=dict(t=5, b=20))
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("EST Strategy (RL-learned)")
        fig2b = go.Figure()
        fig2b.add_trace(go.Scatter(x=result["minute"], y=result["blend"],
            name="Blend", mode="lines+markers",
            line=dict(color="#e05252", width=2), marker=dict(size=4)))
        fig2b.add_trace(go.Scatter(x=result["minute"], y=result["level"],
            name="Level (°C above PWTT)", mode="lines+markers",
            line=dict(color="#9b59b6", width=2, dash="dash"),
            marker=dict(size=4), yaxis="y2"))
        fig2b.add_trace(go.Scatter(x=result["minute"], y=result["dT_dt"],
            name="dT/dt (°C/min)", mode="lines",
            line=dict(color="#888888", width=1, dash="dot"), yaxis="y2"))
        fig2b.update_layout(
            height=240, xaxis_title="Minutes",
            yaxis=dict(title="Blend [0-1]", range=[0,1.05]),
            yaxis2=dict(title="Level / dT/dt", overlaying="y", side="right"),
            legend=dict(orientation="h"), margin=dict(t=5, b=20))
        st.plotly_chart(fig2b, use_container_width=True)

    # Zone distribution bar
    with col_b:
        st.subheader("Zone Distribution")
        zone_counts = result["Zone"].value_counts().reset_index()
        zone_counts.columns = ["Zone", "Minutes"]
        fig3 = px.bar(zone_counts, x="Zone", y="Minutes",
                      color="Zone", color_discrete_map=ZONE_COLORS)
        fig3.update_layout(height=280, margin=dict(t=5, b=30), showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

    with st.expander("Step-by-step data"):
        st.dataframe(result, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 5 — LIVE TRAINING MONITOR
# ═══════════════════════════════════════════════════════════════════════════
def _load_metrics_csvs() -> dict[str, pd.DataFrame]:
    """Load latest metrics CSV per policy from training_logs/."""
    if not LOG_DIR.exists():
        return {}
    latest: dict[str, tuple] = {}
    for f in sorted(LOG_DIR.glob("metrics_*.csv")):
        try:
            df = pd.read_csv(f)
            if len(df) == 0:
                continue
            policy = df["policy"].iloc[0] if "policy" in df.columns else "ALL"
            t = f.stat().st_mtime
            if policy not in latest or t > latest[policy][0]:
                latest[policy] = (t, df, f.name)
        except Exception:
            pass
    return {p: v[1] for p, v in latest.items()}


def _load_steps_csvs() -> dict[str, pd.DataFrame]:
    """Load latest step-level CSV per policy from training_logs/."""
    if not LOG_DIR.exists():
        return {}
    latest: dict[str, tuple] = {}
    for f in sorted(LOG_DIR.glob("steps_*.csv")):
        try:
            df = pd.read_csv(f)
            if len(df) == 0:
                continue
            parts = f.stem.split("_")
            policy = parts[1].upper() if len(parts) > 1 else "ALL"
            t = f.stat().st_mtime
            if policy not in latest or t > latest[policy][0]:
                latest[policy] = (t, df, f.name)
        except Exception:
            pass
    return {p: v[1] for p, v in latest.items()}


def _rmean(s: pd.Series, w: int = 20) -> pd.Series:
    return s.rolling(w, min_periods=1).mean()


POLICY_COLORS = {"COLD": "#4e9af1", "WARM": "#f4a324", "HOLD": "#3ecf8e"}


def page_training_monitor():
    st.header("Live Training Monitor")

    # ── Sidebar controls ─────────────────────────────────────────────────
    refresh   = st.sidebar.toggle("Auto-refresh (10s)", value=True, key="tm_refresh")
    manual    = st.sidebar.button("🔄 Refresh now", key="tm_manual")

    if LOG_DIR.exists():
        csvs = sorted(LOG_DIR.glob("metrics_*.csv"))
        st.sidebar.caption(f"Log dir: `training_logs/`")
        st.sidebar.caption(f"CSV files: {len(csvs)}")
        for f in csvs[-4:]:
            st.sidebar.caption(f"  {f.name}  ({f.stat().st_size//1024} KB)")
    else:
        st.sidebar.warning("No training_logs/ folder yet.")

    policy_dfs = _load_metrics_csvs()
    steps_dfs  = _load_steps_csvs()

    if not policy_dfs:
        st.info("⏳ Waiting for training to start… Run:  `python train_rl.py`")
        if refresh:
            time.sleep(10)
            st.rerun()
        return

    # ── KPI row ──────────────────────────────────────────────────────────
    cols = st.columns(len(policy_dfs) * 3)
    ci   = 0
    for policy, df in sorted(policy_dfs.items()):
        sr = (df["done_reason"] == "success_3min").mean() * 100 if "done_reason" in df.columns else 0
        cols[ci].metric(f"{policy} Episodes", len(df))
        cols[ci+1].metric(f"{policy} Best", f"{df['reward'].max():.1f}")
        cols[ci+2].metric(f"{policy} Success", f"{sr:.0f}%")
        ci += 3

    st.divider()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Reward", "🎯 Band Entry", "🌡️ Overshoot", "🔧 PID Gains", "🎬 Episode Viewer"
    ])

    # ── Tab 1: Reward ────────────────────────────────────────────────────
    with tab1:
        st.subheader("Episode Reward — All Policies")
        fig = go.Figure()
        for policy, df in sorted(policy_dfs.items()):
            c = POLICY_COLORS.get(policy, "#888")
            fig.add_trace(go.Scatter(x=df["timestep"], y=df["reward"],
                name=f"{policy} raw", mode="lines",
                line=dict(color=c, width=1), opacity=0.3))
            fig.add_trace(go.Scatter(x=df["timestep"], y=_rmean(df["reward"]),
                name=f"{policy} avg20", mode="lines",
                line=dict(color=c, width=2.5)))
            best = df["best_reward"].iloc[-1]
            fig.add_hline(y=best, line_dash="dot", line_color=c,
                          annotation_text=f"{policy} best:{best:.1f}")
        fig.update_layout(height=400, xaxis_title="Training Steps",
                          yaxis_title="Reward", legend=dict(orientation="h"),
                          margin=dict(t=10,b=30))
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 2: Band Entry ────────────────────────────────────────────────
    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Steps to Band (RL vs Baseline)")
            fig = go.Figure()
            for policy, df in sorted(policy_dfs.items()):
                c = POLICY_COLORS.get(policy, "#888")
                rl_stb = df[df["steps_to_band"] > 0]["steps_to_band"]
                if len(rl_stb) == 0: continue
                fig.add_trace(go.Scatter(
                    x=df[df["steps_to_band"]>0]["timestep"],
                    y=_rmean(rl_stb, 15), name=f"{policy}",
                    line=dict(color=c, width=2)))
                real = df[df["real_steps_to_band"] > 0]["real_steps_to_band"]
                if len(real) > 0:
                    fig.add_hline(y=real.mean(), line_dash="dot", line_color=c,
                                  annotation_text=f"{policy} baseline:{real.mean():.0f}")
            fig.update_layout(height=300, xaxis_title="Steps",
                              yaxis_title="Steps to band",
                              margin=dict(t=10,b=30))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.subheader("Success Rate over Time")
            fig2 = go.Figure()
            for policy, df in sorted(policy_dfs.items()):
                if "done_reason" not in df.columns: continue
                c = POLICY_COLORS.get(policy, "#888")
                success = (df["done_reason"] == "success_3min").astype(float)
                fig2.add_trace(go.Scatter(
                    x=df["timestep"], y=_rmean(success, 30) * 100,
                    name=f"{policy}", line=dict(color=c, width=2)))
            fig2.update_layout(height=300, xaxis_title="Steps",
                               yaxis_title="Success %",
                               margin=dict(t=10,b=30))
            st.plotly_chart(fig2, use_container_width=True)

    # ── Tab 3: Overshoot ─────────────────────────────────────────────────
    with tab3:
        fig = go.Figure()
        for policy, df in sorted(policy_dfs.items()):
            c = POLICY_COLORS.get(policy, "#888")
            fig.add_trace(go.Scatter(x=df["timestep"],
                y=_rmean(df["max_overshoot"], 20), name=f"{policy}",
                line=dict(color=c, width=2)))
        fig.add_hline(y=0, line_color="green", line_width=1)
        fig.update_layout(height=300, xaxis_title="Steps",
                          yaxis_title="Max overshoot (°C)",
                          margin=dict(t=10,b=30))
        st.plotly_chart(fig, use_container_width=True)

        all_rows = pd.concat(policy_dfs.values(), ignore_index=True)
        if "done_reason" in all_rows.columns:
            rc = all_rows.groupby(["policy","done_reason"]).size().reset_index(name="count")
            figb = go.Figure()
            color_map = {"success_3min":"#3ecf8e","timeout":"#f4a324",
                         "runaway":"#e05252","stuck_above":"#9b59b6"}
            for reason, grp in rc.groupby("done_reason"):
                figb.add_trace(go.Bar(x=grp["policy"], y=grp["count"],
                    name=reason, marker_color=color_map.get(reason,"#888")))
            figb.update_layout(barmode="stack", height=260,
                               margin=dict(t=10,b=30))
            st.plotly_chart(figb, use_container_width=True)

    # ── Tab 4: PID Gains ─────────────────────────────────────────────────
    with tab4:
        for policy, df in sorted(policy_dfs.items()):
            st.markdown(f"**{policy}**")
            c1, c2, c3 = st.columns(3)
            for col, gain, color in [
                (c1,"Ppw","#4e9af1"),(c2,"Ipw","#f4a324"),(c3,"Dpw","#3ecf8e")]:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=df["timestep"],
                    y=_rmean(df[gain], 50), name=gain,
                    line=dict(color=color, width=2)))
                fig.update_layout(height=180, title=gain,
                                  margin=dict(t=25,b=15,l=20,r=20))
                col.plotly_chart(fig, use_container_width=True)

    # ── Tab 5: Episode Viewer ─────────────────────────────────────────────
    with tab5:
        st.subheader("Episode Temperature Viewer")
        if not steps_dfs:
            st.info("No step data yet. Episodes appear here as training runs.")
        else:
            policy_sel = st.selectbox("Policy", sorted(steps_dfs.keys()), key="tm_ep_pol")
            df_s       = steps_dfs[policy_sel]
            episodes   = sorted(df_s["ep_num"].unique())
            ep_labels  = []
            for ep in episodes:
                edf = df_s[df_s["ep_num"]==ep]
                ep_labels.append(
                    f"EP{ep}  [{edf['ep_type'].iloc[0]}]  "
                    f"{edf['press'].iloc[0]}  ({len(edf)} steps)")
            sel = st.selectbox("Episode", ep_labels,
                               index=len(ep_labels)-1, key="tm_ep_sel")
            ep_num = episodes[ep_labels.index(sel)]
            ep_df  = df_s[df_s["ep_num"]==ep_num].sort_values("step").reset_index(drop=True)
            pwtt_v = float(ep_df["PWTT"].iloc[0])

            # Temperature trajectory
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ep_df["step"], y=ep_df["PT100T"],
                name="PT100T", mode="lines+markers",
                line=dict(color="#4e9af1", width=2), marker=dict(size=4)))
            fig.add_trace(go.Scatter(x=ep_df["step"], y=ep_df["EST_Setpoint"],
                name="EST Setpoint", mode="lines",
                line=dict(color="#f4a324", width=2, shape="hv")))
            fig.add_trace(go.Scatter(x=ep_df["step"], y=ep_df["PWTT"],
                name="PWTT", mode="lines",
                line=dict(color="#e05252", dash="dot", width=1.5)))
            x_all = list(ep_df["step"])
            fig.add_trace(go.Scatter(
                x=x_all+x_all[::-1],
                y=[pwtt_v+1.5]*len(x_all)+[pwtt_v]*len(x_all),
                fill="toself", fillcolor="rgba(62,207,142,0.12)",
                line=dict(width=0), name="Ready band"))
            ib = ep_df[ep_df["in_band"]==1]
            if len(ib) > 0:
                fig.add_trace(go.Scatter(x=ib["step"], y=ib["PT100T"],
                    name="In band", mode="markers",
                    marker=dict(color="#3ecf8e", size=8)))
            fig.update_layout(height=360, xaxis_title="Step (min)",
                              yaxis_title="°C",
                              legend=dict(orientation="h"),
                              margin=dict(t=10,b=30))
            st.plotly_chart(fig, use_container_width=True)

            # EST strategy
            if "blend" in ep_df.columns:
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=ep_df["step"], y=ep_df["blend"],
                    name="Blend", line=dict(color="#e05252", width=2)))
                fig2.add_trace(go.Scatter(x=ep_df["step"], y=ep_df["level"],
                    name="Level °C above PWTT",
                    line=dict(color="#9b59b6", width=2, dash="dash"), yaxis="y2"))
                fig2.add_trace(go.Scatter(x=ep_df["step"], y=ep_df["dT_dt"],
                    name="dT/dt", line=dict(color="#888", width=1, dash="dot"),
                    yaxis="y2"))
                fig2.update_layout(height=240, xaxis_title="Step (min)",
                    yaxis=dict(title="Blend [0-1]", range=[0,1.05]),
                    yaxis2=dict(title="Level / dT/dt", overlaying="y", side="right"),
                    legend=dict(orientation="h"), margin=dict(t=10,b=30))
                st.plotly_chart(fig2, use_container_width=True)

    # ── Auto-refresh ──────────────────────────────────────────────────────
    if refresh:
        st.caption(f"⏱ Auto-refreshing every 10s — {time.strftime('%H:%M:%S')}")
        time.sleep(10)
        st.rerun()
    elif manual:
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════
#  LIVE RL SANDBOX — interactive continuous prewarming
#  Set your starting conditions, hit START, then drag PT100T live; the RL
#  controller reacts every tick (EST + PID gains). Auto-heat lets the thermal
#  model drive PT100T for the selected press instead.
# ══════════════════════════════════════════════════════════════════════════
def page_live_sandbox(sim, rl_model):
    import time
    st.header("🎮 Live RL Sandbox — You Are the Press")
    st.caption("Set your starting conditions, hit START — the graph begins and the RL "
               "controller acts every tick (EST + PID gains). Then drag PT100T live and "
               "the RL reacts in real time. Turn on Auto-heat to let the thermal model "
               "move PT100T for the selected press instead.")

    if not any(v is not None for v in rl_model.values()):
        st.warning("No trained RL policies found. Train first with `python train_rl.py`.")
        return

    settings = ESTControlSettings()
    OBSERVE_STEPS = 2
    EST_CEIL_MIN, EST_CEIL_MAX = 175.0, 205.0
    PPW_MIN, PPW_MAX = 1.0, 5.0
    IPW_MIN, IPW_MAX = 0.01, 0.5
    DPW_MIN, DPW_MAX = 1.0, 20.0
    ALPHA = 0.85
    BAND_LOW, BAND_HIGH = -0.5, 1.5

    # ── Config inputs (same fields as the RL Simulator) ──────────────────────
    presses = sim.available_presses()
    c1, c2, c3 = st.columns(3)
    with c1:
        press = st.selectbox("Press", presses, key="sb_press")
        pt0   = st.number_input("Initial PT100T (°C)", value=30.0, step=0.5, key="sb_pt0")
        pwtt  = st.number_input("PWTT (target °C)", 150.0, 190.0, 170.0, 1.0, key="sb_pwtt")
    with c2:
        est0 = st.number_input("Initial EST Setpoint", value=178.0, step=0.5, key="sb_est0")
        ppw0 = st.number_input("Initial Ppw", 1.0, 5.0, 2.0, 0.1, key="sb_ppw0")
        ipw0 = st.number_input("Initial Ipw", 0.01, 0.5, 0.05, 0.01, key="sb_ipw0")
    with c3:
        dpw0          = st.number_input("Initial Dpw", 1.0, 20.0, 15.0, 0.5, key="sb_dpw0")
        policy_choice = st.selectbox("Policy", ["COLD", "WARM", "HOLD"], key="sb_policy")
        auto_mode     = st.toggle("Auto-heat PT100T (physics)", value=False, key="sb_auto",
                                  help="ON: thermal model moves PT100T toward EST for the "
                                       "selected press. OFF: you control PT100T with the slider.")

    # Free-run: RL keeps acting on its own clock without waiting for you to
    # move PT100T. One tick = one sim-minute, exactly like the env.
    fr1, fr2 = st.columns([1, 2])
    with fr1:
        free_run = st.toggle("Auto-run RL (free-run)", value=True, key="sb_freerun",
                             help="ON: the RL controller ticks automatically every "
                                  "interval below, whether or not you touch PT100T. "
                                  "You can still drag PT100T any time to disturb it.")
    with fr2:
        tick_secs = st.slider("Seconds per tick (real time)", 0.2, 3.0, 0.8, 0.1,
                              key="sb_tickspeed",
                              help="Wall-clock pause between RL ticks. Lower = faster animation.")

    model = rl_model.get(policy_choice)
    if model is None:
        st.warning(f"{policy_choice} policy not trained yet.")
        return

    ss = st.session_state
    if "sb_running" not in ss:
        ss.sb_running = False
    if "sb_hist" not in ss:
        ss.sb_hist = []

    # ── Reset uses the config inputs above ───────────────────────────────────
    def _reset_sandbox():
        ss.sb_pt       = float(pt0)
        ss.sb_est      = float(est0)
        ss.sb_prev_pt  = float(pt0)
        ss.sb_ppw, ss.sb_ipw, ss.sb_dpw = float(ppw0), float(ipw0), float(dpw0)
        ss.sb_sadtt      = 0.0
        ss.sb_dadtt      = 0.0
        ss.sb_step       = 0
        ss.sb_resp_sum   = 0.0
        ss.sb_resp_count = 0
        ss.sb_peak       = 0.0
        ss.sb_obs        = np.zeros((20, 18), dtype=np.float32)
        ss.sb_hist       = []
        ss.sb_first_pt   = float(pt0)   # anchor for gain / avg-rate features
        # NOTE: pwtt and press come straight from their widgets each run
        # (keys sb_pwtt / sb_press), so we must NOT copy them into session
        # state — Streamlit forbids writing a key a widget owns.
        # seed the obs window so the RL knows where it begins
        a0 = float(pt0) - float(pwtt)
        h0 = float(est0) - float(pt0)
        seed = np.array([pt0, pwtt, est0, a0, h0, 0.0,
                         ppw0, ipw0, dpw0,
                         1.0 if a0 < -10.0 else 0.0,
                         1.0 if -10.0 <= a0 < -2.0 else 0.0,
                         1.0 if -2.0 <= a0 < BAND_LOW else 0.0,
                         1.0 if a0 >= BAND_LOW else 0.0,
                         0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        ss.sb_obs[:] = seed
        # rolling history for the thermal model (auto-heat)
        ss.sb_history = pd.DataFrame([{
            "Time_in_secs": 0.0, "Press": press,
            "PT100_State_Name": "PreWarming_Running",
            "PT100T": float(pt0), "PWTT": float(pwtt),
            "EST_Setpoint": float(est0), "EST_Actual": float(est0),
            "ADTT": float(pt0) - float(pwtt), "Ppw": float(ppw0), "Ipw": float(ipw0),
            "Ppw_offset": 3.0, "DeltaESTT": 3.0,
            "DeltaPWTT_Tol": 1.5, "DeltaPWTT_Prestretching": 2.0,
        }])
        ss.sb_ready = True   # all required state now exists

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("▶ START / RESET", use_container_width=True, type="primary"):
            _reset_sandbox()
            ss.sb_running = True
    with b2:
        if st.button("⏸ STOP", use_container_width=True):
            ss.sb_running = False
    with b3:
        tick = st.button("⏭ STEP once", use_container_width=True,
                         disabled=not ss.get("sb_running", False))

    if not ss.get("sb_ready", False):
        ss.sb_running = False
        st.info("Set your conditions and hit START to begin a live prewarming.")
        return

    # ── Your live control ────────────────────────────────────────────────────
    st.markdown("#### Your live control")
    nudge = 0.0
    if ss.sb_running:
        if auto_mode:
            st.caption("Auto-heat ON — PT100T follows EST via the thermal model. "
                       "Use the nudge to disturb it and watch the RL recover.")
            nudge = st.slider("Nudge PT100T (°C)", -10.0, 10.0, 0.0, 0.5, key="sb_nudge")
        else:
            st.caption("RL is controlling EST + PID live. Drag PT100T to override the "
                       "temperature any time — the RL reacts on the next tick.")
            ss.sb_pt = st.slider("PT100T (°C) — drag me!", pwtt - 160.0, pwtt + 15.0,
                                 float(ss.sb_pt), 0.5, key="sb_pt_slider")
    else:
        st.caption("Stopped — hit START / RESET to run again.")

    # ── One simulation tick ──────────────────────────────────────────────────
    def _do_tick():
        pt  = float(ss.sb_pt)
        est = float(ss.sb_est)
        adtt     = pt - pwtt
        gradient = pt - ss.sb_prev_pt
        ss.sb_dadtt = gradient if ss.sb_step == 0 else ALPHA*ss.sb_dadtt + (1-ALPHA)*gradient
        dadtt = ss.sb_dadtt

        if -10.0 <= adtt < -2.0: ss.sb_sadtt += adtt
        elif adtt < -10.0:       ss.sb_sadtt = 0.0
        ss.sb_sadtt = float(np.clip(ss.sb_sadtt, -50.0, 50.0))

        heat_gap = est - pt
        zf = 1.0 if adtt < -10.0 else 0.0
        za = 1.0 if -10.0 <= adtt < -2.0 else 0.0
        zn = 1.0 if -2.0 <= adtt < BAND_LOW else 0.0
        zi = 1.0 if adtt >= BAND_LOW else 0.0
        if heat_gap > 1.0 and dadtt > 0.0:
            ss.sb_resp_sum += dadtt/heat_gap; ss.sb_resp_count += 1
        run_resp = ss.sb_resp_sum/ss.sb_resp_count if ss.sb_resp_count > 0 else 0.0
        ss.sb_peak = max(ss.sb_peak, dadtt)
        prog = min(1.0, ss.sb_step / 80.0)
        gain = pt - ss.sb_first_pt
        rate = gain / max(ss.sb_step, 1)

        obs_row = np.array([pt, pwtt, est, adtt, heat_gap, dadtt,
                            ss.sb_ppw, ss.sb_ipw, ss.sb_dpw,
                            zf, za, zn, zi, run_resp, ss.sb_peak, prog, gain, rate],
                           dtype=np.float32)
        ss.sb_obs = np.roll(ss.sb_obs, -1, axis=0)
        ss.sb_obs[19] = obs_row

        action, _ = model.predict(ss.sb_obs, deterministic=True)
        action = np.asarray(action, dtype=np.float32)

        dp, di, dd = float(action[0])*0.5, float(action[1])*0.05, float(action[2])*1.0
        if adtt < -10.0:      di = 0.0
        elif adtt < -2.0:     di = 0.0
        elif adtt < BAND_LOW: dp = 0.0
        else:                 dp = 0.0; di = 0.0
        ss.sb_ppw = float(np.clip(ss.sb_ppw+dp, PPW_MIN, PPW_MAX))
        ss.sb_ipw = float(np.clip(ss.sb_ipw+di, IPW_MIN, IPW_MAX))
        ss.sb_dpw = float(np.clip(ss.sb_dpw+dd, DPW_MIN, DPW_MAX))

        a3 = float(action[3])
        if ss.sb_step < observe_steps_for(ss.sb_first_pt - pwtt):
            new_est = ramp_est(est, est, settings)
        else:
            est_pid = compute_est_target(pt, pwtt, ss.sb_sadtt, dadtt,
                                         PIDParams(ss.sb_ppw, ss.sb_ipw, ss.sb_dpw), settings)
            est_target = est_schedule_target(adtt, pwtt, est_pid, a3, settings, prev_est=est,
                                             peak_end=peak_end_for(ss.sb_first_pt - pwtt))
            new_est = ramp_est(est, est_target, settings)

        ss.sb_prev_pt = pt
        ss.sb_est = float(new_est)

        # ── advance PT100T ──
        if auto_mode:
            # real thermal model drives PT100T toward the new EST for this press
            try:
                next_pt = sim.predict_next_pt100t(ss.sb_history, press, est_setpoint=new_est)
            except Exception:
                next_pt = pt + 0.06 * (new_est - pt)          # fallback first-order
            heat_gap_now = new_est - pt
            if heat_gap_now > 10.0 and (next_pt - pt) < 0.0:
                next_pt = pt + heat_gap_now / 30.0
            ss.sb_pt = float(next_pt + nudge)
        # manual mode: ss.sb_pt stays exactly where you dragged it

        # keep a rolling history so the thermal model has context next tick
        row_h = ss.sb_history.iloc[-1].copy()
        row_h["Time_in_secs"] = float(row_h["Time_in_secs"]) + 60.0
        row_h["PT100T"]       = float(ss.sb_pt)
        row_h["EST_Setpoint"] = float(new_est)
        row_h["ADTT"]         = float(ss.sb_pt) - pwtt
        row_h["Ppw"]          = ss.sb_ppw
        row_h["Ipw"]          = ss.sb_ipw
        ss.sb_history = pd.concat([ss.sb_history, pd.DataFrame([row_h])], ignore_index=True)
        if len(ss.sb_history) > 20:
            ss.sb_history = ss.sb_history.iloc[-20:].reset_index(drop=True)

        ss.sb_step += 1
        ss.sb_hist.append({
            "step": ss.sb_step, "PT100T": round(float(ss.sb_pt),2), "EST": round(new_est,2),
            "PWTT": pwtt, "ADTT": round(float(ss.sb_pt)-pwtt,2), "dT_dt": round(dadtt,3),
            "Ppw": round(ss.sb_ppw,3), "Ipw": round(ss.sb_ipw,4), "Dpw": round(ss.sb_dpw,2),
            "in_band": 1 if (pwtt+BAND_LOW <= ss.sb_pt <= pwtt+BAND_HIGH) else 0,
        })
        if len(ss.sb_hist) > 400:
            ss.sb_hist = ss.sb_hist[-400:]

    # ── Advance: one tick per rerun while running ────────────────────────────
    # Manual mode → a rerun only happens when you drag the slider / press STEP,
    # so each drag reacts once. Auto mode → the loop at the bottom self-reruns.
    if ss.sb_running:
        _do_tick()

    # ── Live readout + chart ─────────────────────────────────────────────────
    if ss.sb_hist:
        last = ss.sb_hist[-1]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("EST (RL)", f"{last['EST']:.1f}°C")
        m2.metric("PT100T",   f"{last['PT100T']:.1f}°C")
        m3.metric("ADTT",     f"{last['ADTT']:.1f}°C")
        m4.metric("Ppw / Dpw", f"{last['Ppw']:.2f} / {last['Dpw']:.1f}")
        m5.metric("In band",  "✅" if last['in_band'] else "—")

        dfh = pd.DataFrame(ss.sb_hist)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dfh["step"], y=dfh["PT100T"], name="PT100T",
                                 line=dict(color="#4e9af1", width=2.5)))
        fig.add_trace(go.Scatter(x=dfh["step"], y=dfh["EST"], name="EST (RL)",
                                 line=dict(color="#f4a324", width=2.5, shape="hv")))
        fig.add_trace(go.Scatter(x=dfh["step"], y=dfh["PWTT"], name="PWTT",
                                 line=dict(color="#e05252", dash="dot", width=1.5)))
        xa = list(dfh["step"])
        fig.add_trace(go.Scatter(x=xa+xa[::-1],
                                 y=[pwtt+BAND_HIGH]*len(xa)+[pwtt+BAND_LOW]*len(xa),
                                 fill="toself", fillcolor="rgba(62,207,142,0.12)",
                                 line=dict(width=0), name="Ready band", showlegend=False))
        fig.update_layout(height=420, xaxis_title="Tick (minutes)",
                          yaxis_title="Temperature (°C)",
                          legend=dict(orientation="h"), margin=dict(t=10, b=30))
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Step-by-step data"):
            st.dataframe(dfh, use_container_width=True)

    # ── Self-rerun loop ──────────────────────────────────────────────────────
    # Run the clock when free-run OR auto-heat is on. Each rerun = one RL tick,
    # so the controller keeps acting on its own without waiting for you to move
    # PT100T. In free-run manual mode PT100T holds at your slider value between
    # drags while the RL keeps controlling EST + PID; drag it any time to disturb.
    if ss.sb_running and (free_run or auto_mode):
        time.sleep(float(tick_secs))
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
def main():
    st.set_page_config(
        page_title="Pre-Warming Suite",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        st.title("Pre-Warming Suite")
        page = st.radio(
            "Navigate",
            ["Dashboard",
             "Virtual Press Simulator",
             "RL on Historical Cycles",
             "RL Simulator",
             "Live RL Sandbox",
             "Live Training Monitor"],
        )
        st.divider()
        st.caption("Phase 1 — Thermal model: Yes")
        cold_ok = (ROOT / "ppo_cold.zip").exists()
        warm_ok = (ROOT / "ppo_warm.zip").exists()
        hold_ok = (ROOT / "ppo_hold.zip").exists()
        st.caption(f"COLD policy: {'✅' if cold_ok else '⚠️ not trained'}")
        st.caption(f"WARM policy: {'✅' if warm_ok else '⚠️ not trained'}")
        st.caption(f"HOLD policy: {'✅' if hold_ok else '⚠️ not trained'}")

    df      = load_data()
    summary = build_cycle_summary(df)
    sim     = load_simulator()
    rl      = load_rl_model()

    if page == "Dashboard":
        page_dashboard(df, summary)
    elif page == "Virtual Press Simulator":
        page_virtual_press(df, sim)
    elif page == "RL on Historical Cycles":
        page_rl_history(df, sim, rl)
    elif page == "RL Simulator":
        page_rl_simulator(sim, rl)
    elif page == "Live RL Sandbox":
        page_live_sandbox(sim, rl)
    elif page == "Live Training Monitor":
        page_training_monitor()


if __name__ == "__main__":
    main()