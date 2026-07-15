"""
Phase 1 simulator core.

Loads thermal_models.pkl produced by train_models.py and rolls PT100T forward.
The simulator always feeds EST_Setpoint into the learned model. Valve_Pct and
EST_Actual are intentionally not required because they follow the setpoint in
the real system and are not the supervised target.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors

from train_models import FEATURE_COLUMNS, STATE_CODE_BY_NAME, add_features, normalize_state_name


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = ROOT / "thermal_models.pkl"


class PressRNN(nn.Module):
    def __init__(self, kind: str, n_features: int, hidden: int = 80, layers: int = 2, dropout: float = 0.15):
        super().__init__()
        rnn_cls = nn.GRU if kind.upper() == "GRU" else nn.LSTM
        self.rnn = rnn_cls(
            n_features,
            hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 48),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        output, _ = self.rnn(x)
        return self.head(output[:, -1, :]).squeeze(-1)


class PressThermalSimulator:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        with self.model_path.open("rb") as f:
            self.artifact = pickle.load(f)
        self.seq_len = int(self.artifact["seq_len"])
        self.feature_columns = list(self.artifact["feature_columns"])
        self.models: Dict[str, nn.Module] = {}
        self.analog_index: Dict[str, NearestNeighbors] = {}
        self.analog_scaler: Dict[str, object] = {}
        self.analog_features = [
            "PT100T",
            "PWTT",
            "EST_Setpoint",
            "ADTT_calc",
            "pt100t_gradient",
            "adtt_gradient",
            "est_minus_pt100t",
            "pwtt_minus_pt100t",
            "time_since_prewarm_start_sec",
            "prewarm_start_pt100t",
        ]
        for press, bundle in self.artifact["press_models"].items():
            if bundle.get("model_family", "torch_rnn") == "torch_rnn":
                model = PressRNN(bundle["model_type"], len(self.feature_columns))
                model.load_state_dict(bundle["state_dict"])
                model.eval()
                self.models[press] = model
            if "prewarm_memory" in bundle and len(bundle["prewarm_memory"]) > 0:
                from sklearn.preprocessing import StandardScaler

                memory = bundle["prewarm_memory"]
                scaler = StandardScaler()
                X_memory = scaler.fit_transform(memory[self.analog_features])
                nn_index = NearestNeighbors(n_neighbors=min(45, len(memory)))
                nn_index.fit(X_memory)
                self.analog_scaler[press] = scaler
                self.analog_index[press] = nn_index

    def available_presses(self) -> List[str]:
        return sorted(self.artifact["press_models"].keys())

    def _bundle(self, press: str) -> Dict[str, object]:
        if press not in self.artifact["press_models"]:
            raise KeyError(f"Unknown press {press!r}. Available: {self.available_presses()}")
        return self.artifact["press_models"][press]

    def _prepare_history(self, history: pd.DataFrame, press: str) -> pd.DataFrame:
        if history.empty:
            raise ValueError("history must contain at least one row")
        h = history.copy()
        h["Press"] = press
        if "Time_in_secs" not in h.columns:
            h["Time_in_secs"] = np.arange(len(h), dtype=float) * 60.0
        if "PT100_State_Name" not in h.columns:
            h["PT100_State_Name"] = "PreWarming_Running"
        for col, default in {
            "PWTT": h["PT100T"].iloc[-1] if "PT100T" in h.columns else 0.0,
            "EST_Setpoint": h["PT100T"].iloc[-1] if "PT100T" in h.columns else 0.0,
            "ADTT": 0.0,
            "Ppw": 2.0,
            "Ipw": 0.01,
            "Ppw_offset": 3.0,
            "DeltaESTT": 3.0,
            "DeltaPWTT_Tol": 1.5,
            "DeltaPWTT_Prestretching": 2.0,
        }.items():
            if col not in h.columns:
                h[col] = default
        if "PT100_State" not in h.columns:
            h["PT100_State"] = h["PT100_State_Name"].map(
                lambda x: STATE_CODE_BY_NAME.get(normalize_state_name(x), 4)
            )
        return h

    def _refresh_dynamic_features(self, history: pd.DataFrame) -> pd.DataFrame:
        """
        Recompute heat-exposure fields during rollouts.

        These features are important when RL creates EST profiles that differ
        from historical manual profiles.
        """
        h = history.copy()
        h["heat_gap_pos"] = (h["EST_Setpoint"].astype(float) - h["PT100T"].astype(float)).clip(lower=0.0)
        h["heat_gap_roll5"] = h["heat_gap_pos"].rolling(5, min_periods=1).sum()
        h["heat_gap_roll10"] = h["heat_gap_pos"].rolling(10, min_periods=1).sum()
        h["est_over_190_roll5"] = (h["EST_Setpoint"].astype(float) - 190.0).clip(lower=0.0).rolling(5, min_periods=1).sum()
        h["est_over_200_roll5"] = (h["EST_Setpoint"].astype(float) - 200.0).clip(lower=0.0).rolling(5, min_periods=1).sum()
        h["est_recent_max10"] = h["EST_Setpoint"].astype(float).rolling(10, min_periods=1).max()
        h["thermal_momentum_5"] = h["PT100T"].astype(float).diff().fillna(0.0).rolling(5, min_periods=1).mean()
        h["thermal_momentum_10"] = h["PT100T"].astype(float).diff().fillna(0.0).rolling(10, min_periods=1).mean()
        # Sequence momentum features — must match train_models.py exactly
        _pt_diff = h["PT100T"].astype(float).diff().fillna(0.0)
        h["pt100t_momentum_3"]  = _pt_diff.rolling(3,  min_periods=1).mean()
        h["pt100t_momentum_5"]  = _pt_diff.rolling(5,  min_periods=1).mean()
        h["pt100t_momentum_10"] = _pt_diff.rolling(10, min_periods=1).mean()
        _gap = (h["EST_Setpoint"].astype(float) - h["PT100T"].astype(float)).clip(lower=0)
        h["cumul_heat_5"]       = _gap.rolling(5,  min_periods=1).sum()
        h["cumul_heat_10"]      = _gap.rolling(10, min_periods=1).sum()
        h["heat_acceleration"]  = _pt_diff.diff().fillna(0.0)
        return h

    def predict_next_pt100t(
        self,
        history: pd.DataFrame,
        press: str,
        est_setpoint: Optional[float] = None,
        method: str = "model",
    ) -> float:
        """
        Predict one next PT100T value from recent history.

        If est_setpoint is supplied, it replaces EST_Setpoint on the current row.
        That is the hook RL will later use after its PID/C# logic computes a new
        EST_Setpoint.
        """
        h = self._prepare_history(history, press)
        if est_setpoint is not None:
            h.loc[h.index[-1], "EST_Setpoint"] = float(est_setpoint)

        h = self._refresh_dynamic_features(h)
        featured = add_features(h, keep_unlabeled=True)
        if len(featured) == 0:
            raise ValueError("history must contain enough rows to create one next-step feature row")
        tail = featured.tail(self.seq_len).copy()
        while len(tail) < self.seq_len:
            tail = pd.concat([tail.iloc[[0]], tail], ignore_index=True)

        bundle = self._bundle(press)
        scaler_x = bundle["feature_scaler"]
        scaler_y = bundle["target_scaler"]
        X = scaler_x.transform(tail[self.feature_columns]).astype(np.float32)
        if method == "analog" and press in self.analog_index:
            row = tail.iloc[[-1]][self.analog_features]
            X_analog = self.analog_scaler[press].transform(row)
            distances, indices = self.analog_index[press].kneighbors(X_analog)
            distances = distances.ravel()
            indices = indices.ravel()
            memory = bundle["prewarm_memory"].iloc[indices]
            weights = 1.0 / np.maximum(distances, 1e-4)
            weights = weights / weights.sum()
            delta = float(np.sum(memory["target_delta_pt100t"].to_numpy(float) * weights))
        elif bundle.get("model_family", "torch_rnn") == "sklearn_delta":
            delta = float(bundle["estimator"].predict(X[-1:, :])[0])
        elif bundle.get("model_family") == "thermal_response":
            thermal_cols = bundle["thermal_feature_columns"]
            thermal_scaler = bundle["thermal_feature_scaler"]
            row = tail.iloc[[-1]][thermal_cols]
            X_response = thermal_scaler.transform(row)
            ratio = float(np.clip(bundle["estimator"].predict(X_response)[0], -0.30, 0.35))
            current_pt100t = float(h["PT100T"].iloc[-1])
            current_est = float(h["EST_Setpoint"].iloc[-1])
            delta = float(np.clip(ratio * (current_est - current_pt100t), -5.0, 8.0))
        else:
            X_t = torch.tensor(X[None, :, :], dtype=torch.float32)
            with torch.no_grad():
                pred_scaled = self.models[press](X_t).cpu().numpy().reshape(-1, 1)
            delta = float(scaler_y.inverse_transform(pred_scaled)[0, 0])
        current_pt100t = float(h["PT100T"].iloc[-1])
        return current_pt100t + delta

    def rollout(
        self,
        initial_history: pd.DataFrame,
        press: str,
        est_setpoints: Iterable[float],
        method: str = "model",
    ) -> pd.DataFrame:
        """
        Roll PT100T forward using a sequence of EST_Setpoint values.

        Returns a dataframe with one row per predicted future step. The starting
        history is not included in the output.
        """
        history = self._prepare_history(initial_history, press).copy().reset_index(drop=True)
        rows = []
        for est in est_setpoints:
            next_pt100t = self.predict_next_pt100t(history, press, est, method=method)
            last = history.iloc[-1].copy()
            next_row = last.copy()
            next_row["Time_in_secs"] = float(last["Time_in_secs"]) + 60.0
            next_row["EST_Setpoint"] = float(est)
            next_row["PT100T"] = next_pt100t
            next_row["ADTT"] = next_pt100t - float(next_row["PWTT"])
            history = pd.concat([history, pd.DataFrame([next_row])], ignore_index=True)
            rows.append(next_row)
        return pd.DataFrame(rows).reset_index(drop=True)

    def rollout_from_known_start(
        self,
        cycle: pd.DataFrame,
        press: str,
        history_before_cycle: Optional[pd.DataFrame] = None,
        method: str = "model",
    ) -> pd.DataFrame:
        """
        Simulate a known prewarming cycle from its real first PT100T.

        This is the correct validation mode for Phase 1 visual inspection:
        anchor the simulator at the selected condition, then let it predict the
        following PT100T movement from the real EST_Setpoint profile.
        """
        if cycle.empty:
            raise ValueError("cycle must contain at least one row")

        parts = []
        if history_before_cycle is not None and not history_before_cycle.empty:
            parts.append(history_before_cycle.copy())
        parts.append(cycle.head(1).copy())
        history = pd.concat(parts, ignore_index=True)

        est_setpoints = cycle["EST_Setpoint"].astype(float).iloc[1:].tolist()
        future = self.rollout(history, press, est_setpoints, method=method)

        first = cycle.head(1).copy().reset_index(drop=True)
        first["PT100T"] = float(cycle["PT100T"].iloc[0])
        if len(future) == 0:
            return first

        return pd.concat([first, future], ignore_index=True)


def load_simulator(model_path: str | Path = DEFAULT_MODEL_PATH) -> PressThermalSimulator:
    return PressThermalSimulator(model_path)


if __name__ == "__main__":
    sim = load_simulator()
    print(f"Loaded {sim.model_path}")
    print(f"Available presses: {', '.join(sim.available_presses())}")