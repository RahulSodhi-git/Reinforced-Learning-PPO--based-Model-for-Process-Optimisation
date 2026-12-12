<p align="center"><img src="assets/animated-control-pipeline.svg" alt="Animated industrial PPO control pipeline" width="100%"></p>

# PPO Controller for Tire-Curing Press Pre-Warming

<p align="center"><strong>A learned digital twin, specialist PPO policies, and deployable ONNX control.</strong></p>

<p align="center"><img alt="PPO" src="https://img.shields.io/badge/RL-PPO-8A2BE2"> <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-digital%20twin-EE4C2C?logo=pytorch&logoColor=white"> <img alt="ONNX" src="https://img.shields.io/badge/ONNX-deployment-005CED?logo=onnx&logoColor=white"> <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-simulator-FF4B4B?logo=streamlit&logoColor=white"></p>

A reinforcement-learning system that learns to **pre-warm tire-curing presses** —
driving each press from a cold/warm start up to its target curing temperature as
**fast as possible, without overshooting**, and then holding it steady in a tight
band until the press is ready to cure.

It replaces hand-tuned PID recipes with a **PPO policy** trained against a
**learned digital twin** of the press's thermal behaviour, and exports the trained
brain to **ONNX** so it can run — and keep learning — on the machine controller.

---

## Why pre-warming matters

In a tire-curing press, the mold must reach and hold a precise temperature before a
green tire can be cured. Bring it up too slowly and you waste energy and cycle time;
bring it up too aggressively and the temperature **overshoots** the target, which
hurts cure quality and stresses the press. Traditionally this ramp is handled by a
PID loop with manually tuned gains that must be re-tuned per press and per starting
condition.

This project reframes pre-warming as a **control-optimisation problem**: learn a
policy that, reading only live sensor features, decides how hard to heat at every
minute so the press reaches its **ready band** early and stays there — for *any*
press, from *any* starting temperature.

---

## How it works

The system is built in two stages: a **digital twin** learned from real press
telemetry, and an **RL controller** trained against that twin.

### 1. Digital twin — the "virtual press" (supervised)

`train_models.py` learns, per press, how the actual mold temperature (`PT100T`)
responds to the heat setpoint (`EST_Setpoint`). It trains:

- **GRU / LSTM sequence models** (PyTorch) that predict the next-step temperature
  change from a window of recent history, plus
- **gradient-boosted / tree / nearest-neighbour "analog" fallbacks** for robustness.

The result is saved to `thermal_models.pkl`. `simulator_core.py` loads it and rolls
the press temperature forward one minute at a time given any sequence of setpoints —
this is the simulator the RL agent practises against, so no real press is needed
during training.

### 2. RL controller — the "brain" (PPO)

`rl_env.py` wraps the simulator in a **Gymnasium** environment. The policy never sees
the press identity — it reads a fixed set of live thermal features (temperature,
distance to target, gradients, heat exposure, etc.) and outputs PID-style controls
plus a heat offset each minute. The reward is engineered around the real objective:

- **reward** for climbing while far below the target and for time spent *inside* the
  ready band,
- **penalties** for overshooting the band, for loitering just below it, and for jerky
  setpoint moves (protecting the heating valve).

`train_rl.py` trains **three specialist PPO policies** — **COLD**, **WARM**, and
**HOLD** — one per starting regime, using
[stable-baselines3](https://github.com/DLR-RM/stable-baselines3) with `VecNormalize`
and optional [MLflow](https://mlflow.org/) logging.

`pid_logic.py` holds the minimal PID math (setpoint equation, ramp limiter, clamps)
that defines the baseline the RL policy learns to beat.

### 3. Deployment to the machine (ONNX)

`onnxconverterV2.py` and `onnxconverterV3.py` export the trained policies to **ONNX**:

- **V2** — a fast **forward-only** (inference) graph.
- **V3** — a full **train + eval + optimizer** graph bundle so the controller can
  keep fine-tuning on the real press. The `VecNormalize` statistics are **baked in as
  a frozen pre-processing layer**, so the machine can feed raw sensor values directly.

This lets the same brain run inside an on-machine (C#) `RLController`.

---

## Dashboard

`app.py` is a multi-page **Streamlit** app for exploring the data and the models:

- **Dashboard** — browse real pre-warming cycles per press.
- **Virtual Press** — validate the digital twin against real history.
- **RL vs History** — compare an RL-optimised ramp against what operators actually did.
- **RL Simulator** — run a chosen policy on a chosen press and starting condition.
- **Training Monitor** — live view of PPO training progress from the logs.
- **Live Sandbox** — drive a policy interactively.

Run it with:

```bash
streamlit run app.py
```

---

## Project layout

| File | Role |
|------|------|
| `train_models.py` | Trains the per-press digital-twin thermal models → `thermal_models.pkl` |
| `simulator_core.py` | Loads the twin and rolls press temperature forward (the RL simulator) |
| `pid_logic.py` | Minimal PID setpoint math, ramp limiter and clamps (the baseline) |
| `rl_env.py` | Gymnasium environment + reward shaping for pre-warming control |
| `train_rl.py` | Trains the COLD / WARM / HOLD PPO specialist policies |
| `onnxconverterV2.py` | Exports a forward-only ONNX inference graph |
| `onnxconverterV3.py` | Exports a trainable ONNX bundle (train + eval + optimizer) |
| `app.py` | Streamlit dashboard + simulator (multi-page) |
| `report_model_selection.py` | Jupyter notebook (model-selection report) |
| `combined_prewarming_dataset.csv` | Real press telemetry used for training (~69k rows) |

---

## Getting started

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the digital twin (produces thermal_models.pkl)
python train_models.py

# 3. Train the RL policies (COLD / WARM / HOLD)
python train_rl.py                 # all three
python train_rl.py --type COLD     # a single specialist

# 4. Explore in the dashboard
streamlit run app.py

# 5. (Optional) Export a policy to ONNX for on-machine deployment
python onnxconverterV2.py          # inference-only graph
python onnxconverterV3.py          # trainable graph bundle
```

Optional experiment tracking:

```bash
python train_rl.py
mlflow ui        # → http://localhost:5000
```

---

## The dataset

`combined_prewarming_dataset.csv` contains real per-minute press telemetry: mold
temperature (`PT100T`), target temperature (`PWTT`), heat setpoint (`EST_Setpoint`),
valve opening, machine state, and PID parameters, across multiple presses and
pre-warming cycles. It is the ground truth the digital twin is fitted to.

> **Note.** Trained artifacts (`thermal_models.pkl`, `ppo_*.zip`, `*.onnx`,
> normalization pickles) and training logs are **not** committed — they are
> regenerated by running the scripts above. See `.gitignore`.

---

## Tech stack

**Python** · **PyTorch** (GRU/LSTM twin + policy nets) · **stable-baselines3 / PPO**
· **Gymnasium** · **scikit-learn** · **MLflow** · **Streamlit + Plotly** ·
**ONNX / ONNX Runtime**
