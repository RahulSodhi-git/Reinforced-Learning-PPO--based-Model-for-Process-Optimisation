"""
onnxconverterV3.py   —   make the 4 LEARNABLE files for V3 (per brain)
=======================================================================
 WHAT IT MAKES  (for each brain: cold / warm / hold)
   <name>_training_model.onnx    the LEARNING graph (forward + backward)
   <name>_eval_model.onnx        forward only  (fast running, like V2)
   <name>_optimizer_model.onnx   the optimizer (AdamW) that does the updating
   <name>_checkpoint             the weights, saved + updated here

 These are the EXACT four files the V3 C# RLController loads.

 NORMALIZATION IS BAKED IN (fixed, not learnable)
   Your models train WITH VecNormalize. The C# feeds RAW obs, so the (obs-mean)/std
   step is baked into the graph as a FROZEN layer that sits BEFORE the trainable
   layers. Learning only touches the upper policy layers; the normalization stats
   never change. (This is the fix vs the earlier V3 script, which had no norm.)

 NO DATA NEEDED: only the .zip and .pkl are read; a dummy input traces the graph.

 WHAT STAYS TRAINABLE
   By default the TOP layers learn on-press (policy head + the actor MLP); the
   lower feature layers AND the normalization are frozen. Flip TRAIN_ALL=True to
   train the whole network (the normalization ALWAYS stays frozen either way).

 HOW TO RUN
   pip install torch stable-baselines3 onnx
   pip install onnxruntime-training      (the training wheel; plain ORT lacks the
                                          artifacts tool. From onnxruntime.ai -> Training)
   python onnxconverterV3.py
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent

# ---- SHAPES (must match the C#) ----
SEQ_LEN = 20
N_FEAT  = 18
FLAT_IN = SEQ_LEN * N_FEAT      # 360
N_ACT   = 4

# ---- YOUR FILES (edit names if different). One entry per brain. ----
MODELS = [
    {"zip": "ppo_cold.zip", "pkl": "ppo_cold_norm.pkl", "name": "cold"},
    {"zip": "ppo_warm.zip", "pkl": "ppo_warm_norm.pkl", "name": "warm"},
    {"zip": "ppo_hold.zip", "pkl": "ppo_hold_norm.pkl", "name": "hold"},
]

OUT_DIR = HERE / "training_artifacts"

# False -> only TOP layers learn (policy head + actor MLP). True -> whole network.
# Normalization is ALWAYS frozen regardless.
TRAIN_ALL = False


class PolicyNet(nn.Module):
    """Raw obs [1,20,18] -> (frozen) normalize -> flatten -> policy -> action [1,4]."""
    def __init__(self, policy, obs_mean, obs_std):
        super().__init__()
        self.policy = policy
        self.register_buffer(
            "obs_mean", torch.tensor(obs_mean, dtype=torch.float32).reshape(1, SEQ_LEN, N_FEAT))
        self.register_buffer(
            "obs_std", torch.tensor(obs_std, dtype=torch.float32).reshape(1, SEQ_LEN, N_FEAT))

    def forward(self, obs):
        obs = (obs - self.obs_mean) / self.obs_std
        obs = torch.clamp(obs, -10.0, 10.0)
        obs = obs.reshape(obs.shape[0], -1)                 # [1,20,18] -> [1,360]
        # direct layer path (traces cleanly; _predict does NOT trace on torch 2.12)
        features = self.policy.extract_features(obs)
        latent_pi = self.policy.mlp_extractor.forward_actor(features)
        return self.policy.action_net(latent_pi)            # [1,4]


def load_norm(pkl_path: Path):
    # Do NOT build the real env (it reads the training CSV -> "missing data").
    # VecNormalize.load only needs the observation/action SPACES; a tiny stub
    # that loads nothing is enough.
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"VecNormalize file not found: {pkl_path}\n"
            f"        These models train WITH normalization, so the .pkl is required.")

    class _SpaceOnlyEnv(gym.Env):
        def __init__(self):
            self.observation_space = spaces.Box(-np.inf, np.inf, (SEQ_LEN, N_FEAT), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (N_ACT,), np.float32)
        def reset(self, *, seed=None, options=None):
            return np.zeros((SEQ_LEN, N_FEAT), np.float32), {}
        def step(self, a):
            return np.zeros((SEQ_LEN, N_FEAT), np.float32), 0.0, False, True, {}

    vn = VecNormalize.load(str(pkl_path), DummyVecEnv([lambda: _SpaceOnlyEnv()]))
    vn.training = False
    vn.norm_reward = False
    mean = vn.obs_rms.mean.astype(np.float32).reshape(SEQ_LEN, N_FEAT)
    std  = np.sqrt(vn.obs_rms.var.astype(np.float32) + 1e-8).reshape(SEQ_LEN, N_FEAT)
    return mean, std


def pick_trainable_names(net: nn.Module):
    all_names = [n for n, _ in net.named_parameters()]
    if TRAIN_ALL:
        return all_names, []
    trainable, frozen = [], []
    for n in all_names:
        if ("action_net" in n) or ("mlp_extractor.policy_net" in n):
            trainable.append(n)
        else:
            frozen.append(n)
    if not trainable:
        return all_names, []
    return trainable, frozen


def export_base_onnx(net, base_path):
    dummy = torch.zeros(1, SEQ_LEN, N_FEAT, dtype=torch.float32)
    with torch.no_grad():
        out = net(dummy)
        assert out.shape == (1, N_ACT), f"expected [1,{N_ACT}], got {tuple(out.shape)}"
    def _do(**kw):
        with torch.no_grad():
            torch.onnx.export(net, dummy, base_path,
                              input_names=["obs"], output_names=["action"],
                              dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}}, **kw)
    try:
        _do(opset_version=17)
    except TypeError:
        _do(opset_version=17, dynamo=False)
    return base_path


def make_artifacts_for(zip_name, pkl_name, name):
    from stable_baselines3 import PPO
    zip_path = HERE / zip_name
    pkl_path = HERE / pkl_name
    if not zip_path.exists():
        print(f"  SKIP  {zip_name} (not found)")
        return False

    print(f"  Loading {zip_name} ...")
    model = PPO.load(str(zip_path), device="cpu")

    obs_mean, obs_std = load_norm(pkl_path)
    print(f"        normalization baked (frozen) from {pkl_name}  (stats {obs_mean.shape})")

    net = PolicyNet(model.policy, obs_mean, obs_std).eval()
    trainable, frozen = pick_trainable_names(net)
    print(f"        trainable params: {len(trainable)}   frozen: {len(frozen)}"
          + ("   (whole network)" if TRAIN_ALL else "   (upper layers only)"))

    OUT_DIR.mkdir(exist_ok=True)
    base_path = str(OUT_DIR / f"{name}_base.onnx")
    export_base_onnx(net, base_path)
    print(f"        base graph written")

    import onnx
    from onnxruntime.training import artifacts
    base = onnx.load(base_path)

    artifacts.generate_artifacts(
        base,
        requires_grad=trainable,
        frozen_params=frozen,
        loss=artifacts.LossType.MSELoss,
        optimizer=artifacts.OptimType.AdamW,
        artifact_directory=str(OUT_DIR),
        prefix=f"{name}_",
    )

    produced = [f"{name}_training_model.onnx", f"{name}_eval_model.onnx",
                f"{name}_optimizer_model.onnx", f"{name}_checkpoint"]
    missing = [p for p in produced if not (OUT_DIR / p).exists()]
    if missing:
        print(f"        WARNING: expected files not found: {missing}")
        return False

    # clean up the temporary base files — they are only scratch used to build the
    # 4 real files. Leaves ONLY the 4 files per policy (like the old export).
    for scratch in (Path(base_path), Path(base_path + ".data"),
                    Path(base_path).with_suffix(".onnx_data")):
        try:
            if scratch.exists():
                scratch.unlink()
        except Exception:
            pass

    print(f"        WROTE 4 files: {', '.join(produced)}")
    return True


def main():
    print("=" * 64)
    print(" V3 artifacts: PPO -> training+eval+optimizer+checkpoint")
    print(" (normalization baked as a FROZEN layer, no data)")
    print("=" * 64)
    any_done = False
    for m in MODELS:
        any_done = make_artifacts_for(m["zip"], m["pkl"], m["name"]) or any_done
    print("=" * 64)
    if any_done:
        print(f" Done. The 4-file bundles are in: {OUT_DIR}")
        print(" Copy them into the folder the V3 C# reads (training_artifacts).")
    else:
        print(" Nothing produced — check names / that onnxruntime-training is installed.")
    print("=" * 64)


if __name__ == "__main__":
    main()