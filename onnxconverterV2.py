"""
export_onnx_all.py
==================
Exports all three specialist policies to ONNX.
Run after training all three:
    python train_cold.py
    python train_warm.py
    python train_hold.py
    python export_onnx_all.py

Produces:
    ppo_cold.onnx   — for presses starting with ADTT < -10
    ppo_warm.onnx   — for presses starting with -10 <= ADTT < -2
    ppo_hold.onnx   — for presses starting with ADTT >= -2
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import onnx as onnx_lib

HERE = Path(__file__).resolve().parent

SEQ_LEN = 20
N_FEAT  = 18   # matches current rl_env (18 features)
OBS_DIM = SEQ_LEN * N_FEAT  # 360
ACT_DIM = 4                  # dPpw, dIpw, dDpw, EST_bias

POLICIES = [
    ("COLD", HERE/"ppo_cold.zip",   HERE/"ppo_cold_norm.pkl",   HERE/"ppo_cold.onnx"),
    ("WARM", HERE/"ppo_warm.zip",   HERE/"ppo_warm_norm.pkl",   HERE/"ppo_warm.onnx"),
    ("HOLD", HERE/"ppo_hold.zip",   HERE/"ppo_hold_norm.pkl",   HERE/"ppo_hold.onnx"),
]


class PolicyWithNormalization(nn.Module):
    def __init__(self, policy, obs_mean: np.ndarray, obs_std: np.ndarray):
        super().__init__()
        self.mlp_extractor = policy.mlp_extractor
        self.action_net    = policy.action_net
        self.obs_mean = nn.Parameter(
            torch.tensor(obs_mean.flatten()[:OBS_DIM], dtype=torch.float32), requires_grad=False)
        self.obs_std  = nn.Parameter(
            torch.tensor(obs_std.flatten()[:OBS_DIM],  dtype=torch.float32), requires_grad=False)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs comes in as [1, SEQ_LEN, N_FEAT] = [1,20,18]  (what the C# sends).
        # Flatten to [1, 360] INSIDE the graph so the network sees what it trained on.
        obs = obs.reshape(obs.shape[0], -1)                 # [1,20,18] -> [1,360]
        obs_norm = (obs - self.obs_mean) / self.obs_std
        obs_norm = torch.clamp(obs_norm, -10.0, 10.0)
        latent_pi, _ = self.mlp_extractor(obs_norm)
        return self.action_net(latent_pi)


def export_one(name: str, zip_path: Path, pkl_path: Path, onnx_path: Path):
    print(f"\n{'-'*60}")
    print(f"  Exporting {name} policy...")
    if not zip_path.exists():
        print(f"  {zip_path.name} not found — skip. Train first with train_{name.lower()}.py")
        return False
    if not pkl_path.exists():
        print(f"  {pkl_path.name} not found — skip.")
        return False

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

    # NOTE: we do NOT import the real training env here. The real env's __init__
    # reads the training CSV / thermal model -> "missing data" on the export box.
    # VecNormalize.load only needs the observation/action SPACES to attach its
    # saved stats to; it never uses the env's data. So we use a tiny space-only
    # stub that loads nothing.
    import gymnasium as gym
    from gymnasium import spaces

    class _SpaceOnlyEnv(gym.Env):
        def __init__(self):
            self.observation_space = spaces.Box(-np.inf, np.inf, (SEQ_LEN, N_FEAT), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)
        def reset(self, *, seed=None, options=None):
            return np.zeros((SEQ_LEN, N_FEAT), np.float32), {}
        def step(self, a):
            return np.zeros((SEQ_LEN, N_FEAT), np.float32), 0.0, False, True, {}

    print(f"  Loading {zip_path.name}...")
    model = PPO.load(str(zip_path))

    print(f"  Loading {pkl_path.name}...")
    dummy = DummyVecEnv([lambda: _SpaceOnlyEnv()])
    normalizer = VecNormalize.load(str(pkl_path), dummy)
    normalizer.training = False; normalizer.norm_reward = False

    obs_mean = normalizer.obs_rms.mean.astype(np.float32).flatten()
    obs_var  = normalizer.obs_rms.var.astype(np.float32).flatten()
    obs_std  = np.sqrt(obs_var + 1e-8)

    # Pad to OBS_DIM if needed
    if len(obs_mean) != OBS_DIM:
        print(f"  Padding obs stats from {len(obs_mean)} to {OBS_DIM}")
        padded_mean = np.zeros(OBS_DIM, dtype=np.float32)
        padded_std  = np.ones(OBS_DIM,  dtype=np.float32)
        n = min(len(obs_mean), OBS_DIM)
        padded_mean[:n] = obs_mean[:n]; padded_std[:n] = obs_std[:n]
        obs_mean = padded_mean; obs_std = padded_std

    wrapped = PolicyWithNormalization(model.policy, obs_mean, obs_std)
    wrapped.eval()

    # Test forward pass — dummy is 3D [1,20,18] to match what the C# feeds
    dummy_input = torch.zeros(1, SEQ_LEN, N_FEAT, dtype=torch.float32)
    with torch.no_grad():
        test_out = wrapped(dummy_input)
    print(f"  Forward pass OK — output: {test_out.detach().numpy()}")

    # Export — force the classic (legacy) exporter with dynamo=False so it works
    # on new torch (2.9+) and stays a SINGLE self-contained file (no .data).
    print(f"  Exporting to {onnx_path.name}...")
    with torch.no_grad():
        try:
            torch.onnx.export(
                wrapped, dummy_input, str(onnx_path),
                export_params=True, opset_version=11, do_constant_folding=True,
                input_names=["obs"], output_names=["action"],
                dynamic_axes={"obs":{0:"batch"},"action":{0:"batch"}},
                dynamo=False,
            )
        except TypeError:
            # older torch: no 'dynamo' kwarg, classic exporter is the default
            torch.onnx.export(
                wrapped, dummy_input, str(onnx_path),
                export_params=True, opset_version=11, do_constant_folding=True,
                input_names=["obs"], output_names=["action"],
                dynamic_axes={"obs":{0:"batch"},"action":{0:"batch"}},
            )

    # Make self-contained (fold any weights back in, delete stray .data)
    model_proto = onnx_lib.load(str(onnx_path))
    onnx_lib.save_model(model_proto, str(onnx_path), save_as_external_data=False)
    for stray in (Path(str(onnx_path) + ".data"), onnx_path.with_suffix(".onnx_data")):
        try:
            if stray.exists(): stray.unlink()
        except Exception:
            pass

    # Verify with the 3D shape the C# actually sends
    import onnxruntime as ort
    sess   = ort.InferenceSession(str(onnx_path))
    result = sess.run(["action"], {"obs": np.zeros((1, SEQ_LEN, N_FEAT), dtype=np.float32)})
    print(f"  ONNX verify OK — actions: {result[0]}")
    print(f"  OK -> {onnx_path.name}")
    return True


def main():
    print("\n" + "="*60)
    print("  ONNX EXPORT — Three Specialist Policies")
    print("="*60)
    print(f"  OBS_DIM = {OBS_DIM}  ({SEQ_LEN} steps x {N_FEAT} features)")
    print(f"  ACT_DIM = {ACT_DIM}  (dPpw, dIpw, dDpw, EST_bias)")

    results = {}
    for name, zip_path, pkl_path, onnx_path in POLICIES:
        results[name] = export_one(name, zip_path, pkl_path, onnx_path)

    print(f"\n{'='*60}")
    print("  SUMMARY:")
    for name, ok in results.items():
        status = "exported" if ok else "skipped"
        print(f"  {name:<6} -> {status}")
    print(f"\n  Copy these to Edge Device (same folder as C# executable):")
    for name, _, _, onnx_path in POLICIES:
        if results.get(name):
            print(f"    {onnx_path.name}")
    print("="*60)


if __name__ == "__main__":
    main()