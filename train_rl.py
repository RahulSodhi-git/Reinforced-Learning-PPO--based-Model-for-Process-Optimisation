"""
train_rl.py  —  PPO Prewarming Specialist Trainer
===================================================

Trains three specialist policies sequentially:
    COLD → WARM → HOLD

Run:
    python train_rl.py              (trains all three)
    python train_rl.py --type COLD  (trains one only)

With MLflow:
    python train_rl.py
    mlflow ui  →  http://localhost:5000

Output:
    ppo_cold.zip  + ppo_cold_norm.pkl  + rl_best_cold/
    ppo_warm.zip  + ppo_warm_norm.pkl  + rl_best_warm/
    ppo_hold.zip  + ppo_hold_norm.pkl  + rl_best_hold/

Every completed episode prints:
    ╔═ [COLD] CUY2D EP3  step 42,000
    ║  ✅ SUCCESS  →band: 18 (real: 21)  in-band: 12  overshoot: 0.00°C
    ║  Reward: 28.42  Best: 31.1  trend: ▁▃▅▇
    ╚═ Ppw=3.24  Ipw=0.042  Dpw=14.2  Gap=12.4°C
"""

from __future__ import annotations

import argparse
import sys
import time
import io
import csv
from pathlib import Path
from datetime import datetime

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TIMESTEPS = 20000
N_ENVS    = 4

class _Tee:
    """
    Writes every print() to both stdout AND a log file simultaneously.
    File is flushed after every write so you can tail -f it live.
    """
    def __init__(self, filepath: Path):
        self.filepath = filepath
        self._file = open(filepath, "w", encoding="utf-8", buffering=1)
        self._stdout = sys.stdout
        print(f"  Logging to: {filepath}")

    def write(self, data):
        self._stdout.write(data)
        self._file.write(data)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def stop(self):
        sys.stdout = self._stdout
        self._file.flush()
        self._file.close()
        print(f"  Log saved: {self.filepath}")

    def fileno(self):
        return self._stdout.fileno()


try:
    import mlflow
    MLFLOW_OK = True
    print("MLflow OK → run:  mlflow ui  →  http://localhost:5000")
except Exception as e:
    MLFLOW_OK = False
    print(f"MLflow unavailable ({e}), continuing without it.")


# ─────────────────────────── callback ───────────────────────────────────────
def make_callback(policy_name: str, csv_writer=None, csv_file=None,
                  steps_csv_writer=None, steps_csv_file=None):
    from stable_baselines3.common.callbacks import BaseCallback

    class _CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self._csv_writer       = csv_writer
            self._csv_file         = csv_file
            self._steps_csv_writer = steps_csv_writer
            self._steps_csv_file   = steps_csv_file
            self._r   = []; self._stb = []; self._sib = []; self._os  = []
            self._ppw = []; self._ipw = []; self._dpw = []; self._gap = []
            self._by_press = {"CUY2D": [], "CUY3G": []}
            self._by_type  = {"COLD": [], "WARM": [], "HOLD": []}
            self._history  = []
            self._best     = -999_999.0
            self._cur_ep   = ""
            self._mlflow_run = None
            self._bufs = [{} for _ in range(N_ENVS)]

        def _on_training_start(self):
            if MLFLOW_OK:
                try:
                    mlflow.set_experiment(f"PreWarming_PPO_{policy_name}")
                    self._mlflow_run = mlflow.start_run(run_name=f"{policy_name}_{int(time.time())}")
                    mlflow.log_params({"n_envs": N_ENVS, "timesteps": TIMESTEPS,
                                       "policy": policy_name, "reward": "episode_end+step_shaping",
                                       "action": "delta_Ppw_Ipw_Dpw_ESTblend",
                                       "est_level_max": 40.0, "W_OVER": 15.0})
                except Exception as exc:
                    print(f"MLflow: {exc}")

        def _on_training_end(self):
            if MLFLOW_OK and self._mlflow_run:
                try: mlflow.end_run()
                except Exception: pass

        def _on_step(self) -> bool:
            infos = self.locals.get("infos", [])
            dones = self.locals.get("dones", [])

            for env_idx, info in enumerate(infos):
                if "PT100T" in info and "ep_num" in info:
                    k = f"{info.get('press','')}_{info.get('ep_num',0)}"
                    if k not in self._bufs[env_idx]:
                        self._bufs[env_idx][k] = []
                    self._bufs[env_idx][k].append({
                        "s": info.get("step_idx", 0),
                        "T": round(float(info["PT100T"]), 2),
                        "E": round(float(info.get("EST_Setpoint", 0.0)), 2),
                        "G": round(float(info.get("heat_gap", 0.0)), 2),
                        "P": round(float(info.get("Ppw", 0.0)), 3),
                        "I": round(float(info.get("Ipw", 0.0)), 4),
                        "D": round(float(info.get("Dpw", 0.0)), 1),
                        "A": round(float(info.get("ADTT", 0.0)), 2),
                        "B":  bool(info.get("in_band", False)),
                        "BL": round(float(info.get("blend", 0.0)), 2),
                        "LV": round(float(info.get("level", 0.0)), 1),
                        "dT": round(float(info.get("dpt100t", 0.0)), 2),
                    })

                for key, lst in [("Ppw",self._ppw),("Ipw",self._ipw),
                                  ("Dpw",self._dpw),("heat_gap",self._gap)]:
                    if key in info: lst.append(float(info[key]))

                press = info.get("press","")
                adtt_abs = abs(float(info.get("ADTT", 999.0)))
                if press in self._by_press: self._by_press[press].append(adtt_abs)
                ep_type = info.get("ep_type","")
                if ep_type in self._by_type: self._by_type[ep_type].append(adtt_abs)
                if "ep_num" in info:
                    self._cur_ep = (f"{info.get('press','')} EP{info['ep_num']} "
                                    f"[{info.get('ep_type','')}]")

                if len(dones) > env_idx and bool(dones[env_idx]) and "episode" in info:
                    r        = float(info["episode"]["r"])
                    stb      = info.get("steps_to_band")
                    sib      = int(info.get("steps_in_band", 0))
                    mos      = float(info.get("max_overshoot", 0.0))
                    ppw      = float(info.get("Ppw", 0.0))
                    ipw      = float(info.get("Ipw", 0.0))
                    dpw      = float(info.get("Dpw", 0.0))
                    gap      = float(info.get("heat_gap", 0.0))
                    pwtt     = float(info.get("PWTT", 0.0))
                    real_stb = info.get("real_steps_to_band")
                    done_r   = info.get("done_reason", "?")
                    consec   = info.get("consec_in_band", 0)
                    k        = f"{info.get('press','')}_{info.get('ep_num',0)}"
                    steps    = self._bufs[env_idx].pop(k, [])

                    self._r.append(r); self._stb.append(stb or 0)
                    self._sib.append(sib); self._os.append(mos)
                    if r > self._best: self._best = r

                    vals  = self._r[-12:]; lo,hi = min(vals),max(vals)
                    spark = "".join(" ▁▂▃▄▅▆▇█"[int((v-lo)/max(hi-lo,1e-6)*8)] for v in vals)
                    flag  = ("✅ SUCCESS"    if done_r=="success_3min"
                             else ("💥 RUNAWAY"   if done_r=="runaway"
                             else ("🔒 STUCK"     if done_r=="stuck_above"
                             else "⏱ TIMEOUT")))

                    print(f"\n  ╔═ [{policy_name}] {self._cur_ep}  step {self.num_timesteps:,}")
                    print(f"  ║  {flag}  →band: {stb if stb else 'never'}  "
                          f"(real: {real_stb if real_stb is not None else '—'})  "
                          f"in-band: {sib}  consec: {consec}  overshoot: {mos:.3f}°C")
                    print(f"  ║  Reward: {r:.2f}  Best: {self._best:.2f}  trend: {spark}")
                    print(f"  ╚═ Ppw={ppw:.3f}  Ipw={ipw:.4f}  "
                          f"Dpw={dpw:.1f}  Gap={gap:.1f}°C  PWTT={pwtt:.1f}°C")

                    if steps:
                        W = 66
                        print(f"  {'─'*W}")
                        print(f"  {'Stp':>4} {'PT100T':>8} {'EST':>8} "
                              f"{'Gap':>7} {'Ppw':>6} {'Ipw':>7} "
                              f"{'Dpw':>5} {'Blen':>5} {'Lvl':>5} {'dT/dt':>6} {'ADTT':>8}  Band")
                        print(f"  {'─'*W}")
                        for s in steps:
                            bm = "✓ BAND" if s["B"] else ""
                            print(f"  {s['s']:>4} {s['T']:>7.2f}°C "
                                  f"{s['E']:>7.2f}°C {s['G']:>6.2f} "
                                  f"{s['P']:>6.3f} {s['I']:>7.4f} "
                                  f"{s['D']:>5.1f} {s.get('BL',0.0):>5.2f} "
                                  f"{s.get('LV',0.0):>5.1f} {s.get('dT',0.0):>6.2f} "
                                  f"{s['A']:>8.2f}°C  {bm}")
                        print(f"  {'─'*W}")

                    # ── Write to CSV (live updating) ─────────────────
                    if self._csv_writer is not None:
                        try:
                            self._csv_writer.writerow([
                                self.num_timesteps, policy_name,
                                info.get("press",""), info.get("ep_type",""),
                                info.get("ep_num",0),
                                round(r,4), round(self._best,4),
                                stb or -1, real_stb if real_stb is not None else -1,
                                sib, consec, round(mos,4), done_r,
                                round(ppw,4), round(ipw,5), round(dpw,2),
                                round(pwtt,2), round(gap,2),
                            ])
                            if self._csv_file:
                                self._csv_file.flush()
                        except Exception as e:
                            print(f"CSV write error: {e}")

                    # ── Write step-level data to steps CSV ───────────────
                    if self._steps_csv_writer is not None and steps:
                        ep_num_s  = info.get("ep_num", 0)
                        ep_type_s = info.get("ep_type", "")
                        press_s   = info.get("press", "")
                        pwtt_s    = round(pwtt, 2)
                        for s in steps:
                            try:
                                self._steps_csv_writer.writerow([
                                    ep_num_s, ep_type_s, press_s,
                                    s["s"], s["T"], s["E"], pwtt_s,
                                    s["A"], s["P"], s["I"], s["D"],
                                    s.get("BL", 0.0), s.get("LV", 0.0),
                                    s.get("dT", 0.0), 1 if s["B"] else 0,
                                ])
                            except Exception:
                                pass
                        if self._steps_csv_file:
                            self._steps_csv_file.flush()

                    if MLFLOW_OK and self._mlflow_run:
                        try:
                            mlflow.log_metrics({"ep_reward": r, "ep_stb": float(stb or 0),
                                                "ep_sib": float(sib), "ep_overshoot": mos,
                                                "ep_ppw": ppw, "ep_ipw": ipw, "ep_dpw": dpw},
                                               step=self.num_timesteps)
                        except Exception: pass

            if self.num_timesteps % 10_000 == 0 and self._r:
                def m50(lst): return float(np.mean(lst[-50:])) if lst else 0.0
                r50  = m50(self._r);  stb_ = m50(self._stb); sib_ = m50(self._sib)
                os_  = m50(self._os); ppw_ = m50(self._ppw); ipw_ = m50(self._ipw)
                dpw_ = m50(self._dpw); gap_ = m50(self._gap)
                c2   = m50(self._by_press["CUY2D"]); c3 = m50(self._by_press["CUY3G"])
                cold = m50(self._by_type["COLD"]); warm = m50(self._by_type["WARM"])
                hold = m50(self._by_type["HOLD"])
                self._history.append(r50)
                vals  = self._history[-12:]; lo,hi = min(vals),max(vals)
                spark = "".join(" ▁▂▃▄▅▆▇█"[int((v-lo)/max(hi-lo,1e-6)*8)] for v in vals)
                pct   = self.num_timesteps / TIMESTEPS
                bar   = "█"*int(pct*28) + "░"*(28-int(pct*28))
                print(f"\n{'═'*68}")
                print(f"  [{policy_name}] {self.num_timesteps:>8,}/{TIMESTEPS:,}  [{bar}] {pct*100:.0f}%  {self._cur_ep}")
                print(f"  Reward avg50: {r50:.1f}  best: {self._best:.1f}  trend: {spark}")
                print(f"  →band: {stb_:.1f}  in-band: {sib_:.1f}  overshoot: {os_:.3f}°C")
                print(f"  gap: {gap_:.1f}°C  Ppw: {ppw_:.2f}  Ipw: {ipw_:.4f}  Dpw: {dpw_:.1f}")
                print(f"  CUY2D |ADTT|: {c2:.2f}°C  CUY3G: {c3:.2f}°C")
                print(f"  COLD: {cold:.2f}°C  WARM: {warm:.2f}°C  HOLD: {hold:.2f}°C")
                print(f"{'═'*68}")
                if MLFLOW_OK and self._mlflow_run:
                    try:
                        mlflow.log_metrics({
                            "reward_avg50": r50, "steps_to_band": stb_,
                            "steps_in_band": sib_, "overshoot": os_,
                            "mean_ppw": ppw_, "mean_ipw": ipw_, "mean_dpw": dpw_,
                            "CUY2D_adtt": c2, "CUY3G_adtt": c3,
                            "COLD_adtt": cold, "WARM_adtt": warm, "HOLD_adtt": hold,
                        }, step=self.num_timesteps)
                    except Exception: pass
            return True

    return _CB()


# ─────────────────────────── train one specialist ───────────────────────────
def train_specialist(policy_name: str) -> None:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize
    from rl_env import PreWarmingEnv

    descriptions = {
        "COLD": "ADTT < -10 at start  |  learns: FAR → APPROACH → CLOSE → IN BAND",
        "WARM": "-10 ≤ ADTT < -2      |  learns: APPROACH → CLOSE → IN BAND",
        "HOLD": "ADTT ≥ -2            |  learns: CLOSE → IN BAND",
    }

    print("\n" + "="*68)
    print(f"  PPO {policy_name} SPECIALIST")
    print(f"  {descriptions[policy_name]}")
    print(f"  {TIMESTEPS:,} steps  ×  {N_ENVS} envs")
    print("="*68)
    print("""
  Tip: pipe output so you can review any episode later:
    python train_rl.py 2>&1 | tee training_log.txt
  Search for "╔═ [COLD]" or "╔═ [WARM]" or "╔═ [HOLD]" to find any episode.
""")

    # ── Start live log file + metrics CSV for this specialist ───────────────
    log_dir = HERE / "training_logs"
    log_dir.mkdir(exist_ok=True)
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path   = log_dir / f"train_{policy_name.lower()}_{timestamp}.txt"
    csv_path   = log_dir / f"metrics_{policy_name.lower()}_{timestamp}.csv"
    tee        = _Tee(log_path)
    sys.stdout = tee

    # Open CSV and write header — flushed after every row for live reading
    _csv_file   = open(csv_path, "w", newline="", encoding="utf-8", buffering=1)
    _csv_writer = csv.writer(_csv_file)
    _csv_writer.writerow([
        "timestep","policy","press","ep_type","ep_num",
        "reward","best_reward","steps_to_band","real_steps_to_band",
        "steps_in_band","consec_in_band","max_overshoot","done_reason",
        "Ppw","Ipw","Dpw","PWTT","heat_gap",
    ])
    _csv_file.flush()

    # Step-level CSV — one row per step for temperature trajectory plots
    steps_csv_path   = log_dir / f"steps_{policy_name.lower()}_{timestamp}.csv"
    _steps_csv_file  = open(steps_csv_path, "w", newline="", encoding="utf-8", buffering=1)
    _steps_csv_writer = csv.writer(_steps_csv_file)
    _steps_csv_writer.writerow([
        "ep_num","ep_type","press","step",
        "PT100T","EST_Setpoint","PWTT","ADTT","Ppw","Ipw","Dpw",
        "blend","level","dT_dt","in_band"
    ])
    _steps_csv_file.flush()
    print(f"  Metrics CSV: {csv_path}")
    print(f"  Steps CSV:   {steps_csv_path}")

    save_dir = HERE / f"rl_best_{policy_name.lower()}"
    save_dir.mkdir(exist_ok=True)

    # Pass episode_type to env via lambda — each specialist gets its own episodes
    def make_env():
        return PreWarmingEnv(episode_type=policy_name)

    print("Building environments…")
    train_env = make_vec_env(make_env, n_envs=N_ENVS)
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True)
    eval_env  = make_vec_env(make_env, n_envs=1)
    eval_env  = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)

    model = PPO(
        "MlpPolicy", train_env,
        learning_rate = 3e-4,
        n_steps       = 512,
        batch_size    = 256,
        n_epochs      = 10,
        gamma         = 0.99,
        gae_lambda    = 0.95,
        clip_range    = 0.2,
        ent_coef      = 0.01,
        policy_kwargs = dict(net_arch=[256, 256]),
        verbose       = 0,
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path = str(save_dir),
        eval_freq            = max(5_000 // N_ENVS, 1),
        n_eval_episodes      = 5,
        deterministic        = True,
        verbose              = 0,
    )
    log_cb = make_callback(policy_name,
                          csv_writer=_csv_writer, csv_file=_csv_file,
                          steps_csv_writer=_steps_csv_writer,
                          steps_csv_file=_steps_csv_file)

    print(f"Training {TIMESTEPS:,} steps across {N_ENVS} envs…\n")
    model.learn(total_timesteps=TIMESTEPS, callback=[eval_cb, log_cb], progress_bar=False)

    policy_path  = HERE / f"ppo_{policy_name.lower()}.zip"
    vecnorm_path = HERE / f"ppo_{policy_name.lower()}_norm.pkl"
    model.save(str(policy_path))
    train_env.save(str(vecnorm_path))

    print(f"\n✓ Policy  → {policy_path}")
    print(f"✓ VecNorm → {vecnorm_path}")
    print(f"✓ Best    → {save_dir}/best_model.zip")
    print(f"✓ Metrics → {csv_path}")
    if MLFLOW_OK:
        print(f"✓ MLflow  → mlflow ui → http://localhost:5000")
    _csv_file.flush()
    _csv_file.close()
    _steps_csv_file.flush()
    _steps_csv_file.close()
    tee.stop()


# ─────────────────────────── main ───────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO specialist policies for prewarming")
    parser.add_argument(
        "--type",
        choices=["COLD", "WARM", "HOLD", "ALL"],
        default="ALL",
        help="Which specialist to train. ALL trains COLD then WARM then HOLD sequentially.",
    )
    args = parser.parse_args()

    if args.type == "ALL":
        print("\n" + "="*68)
        print("  Training ALL THREE specialists: COLD → WARM → HOLD")
        print("="*68)
        for policy in ["COLD", "WARM", "HOLD"]:
            train_specialist(policy)
        print("\n" + "="*68)
        print("  ALL THREE SPECIALISTS TRAINED")
        print("  Run:  python export_onnx_all.py  to export to ONNX")
        print("="*68)
    else:
        train_specialist(args.type)
        print(f"\n  Run:  python export_onnx_all.py  to export {args.type} to ONNX")


if __name__ == "__main__":
    main()