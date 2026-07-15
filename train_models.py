"""
Phase 1 press behavior trainer.

Goal:
    Learn a supervised virtual press that replicates PT100T movement from the
    real history. This is not the RL optimizer. It only learns how the press
    behaved when operators used fixed recipe/P/I settings.

Important design choices:
    - Target is PT100T only, trained as next-step delta.
    - EST_Setpoint is a mandatory input because it is the control signal.
    - ADTT is treated as PT100T's position relative to PWTT.
    - PT100T/ADTT gradients tell how fast the press is moving toward PWTT.
    - All machine states are preserved as context, including previous state.
"""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent
DEFAULT_CSV = ROOT / "combined_prewarming_dataset.csv"
DEFAULT_OUT = ROOT / "thermal_models.pkl"

STATE_CODE_BY_NAME = {
    "Off": 0,
    "On": 1,
    "PreWarming": 2,
    "PreWarming_Waiting": 3,
    "PreWarming_Running": 4,
    "FastPreWarming": 5,
    "FastPreWarming_RampUp": 6,
    "FastPreWarming_PlatenBoost": 7,
    "FastPreWarming_RampDown": 8,
    "FastPreWarming_Stabilization": 9,
    "ReadyToOpen": 10,
    "PressIsOpen": 11,
    "ReadyToLoad": 12,
    "Waiting": 13,
    "Curing": 14,
    "Curing_Holding": 15,
    "Curing_Running": 16,
    "HoldingAfterCure": 17,
    "PressIsOpenAndNotReady": 18,
}

NUMERIC_COLUMNS = [
    "PT100T",
    "PWTT",
    "EST_Setpoint",
    "ADTT",
    "Ppw",
    "Ipw",
    "Ppw_offset",
    "DeltaESTT",
    "DeltaPWTT_Tol",
    "DeltaPWTT_Prestretching",
]

FEATURE_COLUMNS = [
    "PT100T",
    "PWTT",
    "EST_Setpoint",
    "ADTT_calc",
    "ADTT_raw",
    "pt100t_gradient",
    "adtt_gradient",
    "est_gradient",
    "est_minus_pt100t",
    "est_minus_pwtt",
    "pwtt_minus_pt100t",
    "heat_gap_pos",
    "heat_gap_roll5",
    "heat_gap_roll10",
    "est_over_190_roll5",
    "est_over_200_roll5",
    "est_recent_max10",
    "thermal_momentum_5",
    "thermal_momentum_10",
    "adtt_zone_far",
    "adtt_zone_approach",
    "adtt_zone_close",
    "adtt_zone_above",
    "state_code",
    "prev_state_code",
    "state_changed",
    "time_delta_sec",
    "time_in_state_sec",
    "time_since_prewarm_start_sec",
    "prewarm_start_pt100t",
    "prev_curing_pt100t",
    "Ppw",
    "Ipw",
    "Ppw_offset",
    "DeltaESTT",
    "DeltaPWTT_Tol",
    "DeltaPWTT_Prestretching",
]

THERMAL_RESPONSE_FEATURES = [
    "PT100T",
    "PWTT",
    "EST_Setpoint",
    "ADTT_calc",
    "pt100t_gradient",
    "adtt_gradient",
    "est_gradient",
    "est_minus_pt100t",
    "pwtt_minus_pt100t",
    "time_since_prewarm_start_sec",
    "prewarm_start_pt100t",
    "Ppw",
    "Ipw",
    "DeltaPWTT_Tol",
    # Sequence momentum features — capture thermal inertia the tree can't see
    "pt100t_momentum_3",    # mean dT over last 3 steps
    "pt100t_momentum_5",    # mean dT over last 5 steps
    "pt100t_momentum_10",   # mean dT over last 10 steps
    "cumul_heat_5",         # sum of (EST-PT) over last 5 steps
    "cumul_heat_10",        # sum of (EST-PT) over last 10 steps
    "heat_acceleration",    # change in heating rate (d2T)
]


def normalize_state_name(value: object) -> str:
    text = str(value).strip()
    aliases = {
        "off": "Off",
        "on": "On",
        "pre warming": "PreWarming",
        "prewarming": "PreWarming",
        "pre warming waiting": "PreWarming_Waiting",
        "pre warming running": "PreWarming_Running",
        "ffast pre warming": "FastPreWarming",
        "fast pre warming": "FastPreWarming",
        "ffast pre warming ramp up": "FastPreWarming_RampUp",
        "fast pre warming ramp up": "FastPreWarming_RampUp",
        "ffast pre warming platen boost": "FastPreWarming_PlatenBoost",
        "fast pre warming platen boost": "FastPreWarming_PlatenBoost",
        "ffast pre warming ramp down": "FastPreWarming_RampDown",
        "fast pre warming ramp down": "FastPreWarming_RampDown",
        "ffast pre warming stabilization": "FastPreWarming_Stabilization",
        "fast pre warming stabilization": "FastPreWarming_Stabilization",
        "ready to open": "ReadyToOpen",
        "press is open": "PressIsOpen",
        "ready to load": "ReadyToLoad",
        "waiting": "Waiting",
        "curing": "Curing",
        "curing_handling": "Curing_Holding",
        "curing holding": "Curing_Holding",
        "curing_running": "Curing_Running",
        "curing running": "Curing_Running",
        "holding after cure": "HoldingAfterCure",
        "pressis open but not ready": "PressIsOpenAndNotReady",
        "press is open and not ready": "PressIsOpenAndNotReady",
    }
    return aliases.get(text.lower(), text)


def adtt_zone(adtt: pd.Series) -> pd.Series:
    return pd.cut(
        adtt,
        bins=[-np.inf, -10.0, -2.0, 0.0, np.inf],
        labels=["far", "approach", "close", "above"],
        right=False,
    ).astype(str)


def add_features(df: pd.DataFrame, keep_unlabeled: bool = False) -> pd.DataFrame:
    df = df.copy()
    if "RealTimestamp" in df.columns:
        df["RealTimestamp"] = pd.to_datetime(df["RealTimestamp"], errors="coerce")
        sort_cols = ["Press", "RealTimestamp", "Time_in_secs"]
    else:
        sort_cols = ["Press", "Time_in_secs"]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[NUMERIC_COLUMNS] = df.groupby("Press", group_keys=False)[NUMERIC_COLUMNS].apply(
        lambda g: g.ffill().bfill()
    )

    df["state_name_norm"] = df["PT100_State_Name"].map(normalize_state_name)
    df["state_code"] = df["state_name_norm"].map(STATE_CODE_BY_NAME)
    if "PT100_State" in df.columns:
        df["state_code"] = df["state_code"].fillna(pd.to_numeric(df["PT100_State"], errors="coerce"))
    df["state_code"] = df["state_code"].fillna(-1).astype(float)

    by_press = df.groupby("Press", group_keys=False)
    df["prev_state_code"] = by_press["state_code"].shift(1).fillna(df["state_code"])
    df["state_changed"] = (df["state_code"] != df["prev_state_code"]).astype(float)
    df["time_delta_sec"] = by_press["Time_in_secs"].diff().fillna(60.0).clip(lower=1.0, upper=600.0)

    df["ADTT_calc"] = df["PT100T"] - df["PWTT"]
    df["ADTT_raw"] = df["ADTT"].fillna(df["ADTT_calc"])
    df["pt100t_gradient"] = by_press["PT100T"].diff().fillna(0.0) / df["time_delta_sec"] * 60.0
    df["adtt_gradient"] = by_press["ADTT_calc"].diff().fillna(0.0) / df["time_delta_sec"] * 60.0
    df["est_gradient"] = by_press["EST_Setpoint"].diff().fillna(0.0) / df["time_delta_sec"] * 60.0

    df["est_minus_pt100t"] = df["EST_Setpoint"] - df["PT100T"]
    df["est_minus_pwtt"] = df["EST_Setpoint"] - df["PWTT"]
    df["pwtt_minus_pt100t"] = df["PWTT"] - df["PT100T"]
    df["heat_gap_pos"] = (df["EST_Setpoint"] - df["PT100T"]).clip(lower=0.0)

    zones = pd.get_dummies(adtt_zone(df["ADTT_calc"]), prefix="adtt_zone")
    for col in ["adtt_zone_far", "adtt_zone_approach", "adtt_zone_close", "adtt_zone_above"]:
        df[col] = zones[col].astype(float) if col in zones else 0.0

    pieces = []
    for _, g in df.groupby("Press", sort=False):
        g = g.copy()
        state_block = g["state_changed"].cumsum()
        g["time_in_state_sec"] = g.groupby(state_block)["time_delta_sec"].cumsum() - g["time_delta_sec"]

        is_prewarm = g["state_name_norm"].eq("PreWarming_Running")
        prewarm_block = (is_prewarm & ~is_prewarm.shift(fill_value=False)).cumsum()
        g["time_since_prewarm_start_sec"] = 0.0
        g["prewarm_start_pt100t"] = g["PT100T"]
        for block_id, idx in g[is_prewarm].groupby(prewarm_block[is_prewarm]).groups.items():
            idx = list(idx)
            elapsed = g.loc[idx, "time_delta_sec"].cumsum() - g.loc[idx, "time_delta_sec"]
            g.loc[idx, "time_since_prewarm_start_sec"] = elapsed
            g.loc[idx, "prewarm_start_pt100t"] = float(g.loc[idx[0], "PT100T"])

        curing_mask = g["state_name_norm"].isin(["Curing", "Curing_Holding", "Curing_Running"])
        g["prev_curing_pt100t"] = g["PT100T"].where(curing_mask).ffill().fillna(g["PT100T"])
        g["heat_gap_roll5"] = g["heat_gap_pos"].rolling(5, min_periods=1).sum()
        g["heat_gap_roll10"] = g["heat_gap_pos"].rolling(10, min_periods=1).sum()
        g["est_over_190_roll5"] = (g["EST_Setpoint"] - 190.0).clip(lower=0.0).rolling(5, min_periods=1).sum()
        g["est_over_200_roll5"] = (g["EST_Setpoint"] - 200.0).clip(lower=0.0).rolling(5, min_periods=1).sum()
        g["est_recent_max10"] = g["EST_Setpoint"].rolling(10, min_periods=1).max()
        g["thermal_momentum_5"] = g["pt100t_gradient"].rolling(5, min_periods=1).mean()
        g["thermal_momentum_10"] = g["pt100t_gradient"].rolling(10, min_periods=1).mean()
        # Sequence momentum features for ThermalResponse tree model
        g["pt100t_momentum_3"]  = g["pt100t_gradient"].rolling(3,  min_periods=1).mean()
        g["pt100t_momentum_5"]  = g["pt100t_gradient"].rolling(5,  min_periods=1).mean()
        g["pt100t_momentum_10"] = g["pt100t_gradient"].rolling(10, min_periods=1).mean()
        _gap = (g["EST_Setpoint"].astype(float) - g["PT100T"].astype(float)).clip(lower=0)
        g["cumul_heat_5"]       = _gap.rolling(5,  min_periods=1).sum()
        g["cumul_heat_10"]      = _gap.rolling(10, min_periods=1).sum()
        g["heat_acceleration"]  = g["pt100t_gradient"].diff().fillna(0.0)
        pieces.append(g)

    df = pd.concat(pieces, ignore_index=True)
    df["target_next_pt100t"] = df.groupby("Press")["PT100T"].shift(-1)
    df["target_delta_pt100t"] = df["target_next_pt100t"] - df["PT100T"]
    df["target_is_prewarm"] = df.groupby("Press")["state_name_norm"].shift(-1).eq("PreWarming_Running")
    if not keep_unlabeled:
        df = df.dropna(subset=["target_next_pt100t", "target_delta_pt100t"])
    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


def drop_suspicious_prewarming_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove suspicious prewarming target rows from training.

    This does not remove the earlier states as history. It only prevents clearly
    abnormal PT100_State=4 blocks from teaching the model impossible dynamics,
    such as huge PT100T jumps or cooling while EST is strongly above PT100T.
    """
    keep = pd.Series(True, index=df.index)

    for press, g in df.groupby("Press", sort=False):
        g = g.copy().sort_values("Time_in_secs")
        is_pw = g["state_name_norm"].eq("PreWarming_Running")
        starts = is_pw & ~is_pw.shift(fill_value=False)
        cycle_id = starts.cumsum()

        for _, idx in g[is_pw].groupby(cycle_id[is_pw]).groups.items():
            idx = list(idx)
            cycle = g.loc[idx]
            if len(cycle) < 3:
                continue
            dt_min = cycle["Time_in_secs"].diff().fillna(60.0).replace(0, 60.0) / 60.0
            dpt = cycle["PT100T"].diff().fillna(0.0) / dt_min
            thermal_gap = cycle["EST_Setpoint"] - cycle["PT100T"]
            large_jump_count = int((dpt.abs() > 8.0).sum())
            cooling_high_est_count = int(((thermal_gap > 15.0) & (dpt < -0.5)).sum())

            if large_jump_count > 0 or cooling_high_est_count >= 2:
                keep.loc[idx] = False

    removed = int((~keep).sum())
    if removed:
        print(f"Filtered suspicious prewarming target rows: {removed:,}")
    return df[keep].copy()


class SequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, w: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.w = torch.tensor(w, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int):
        return self.X[index], self.y[index], self.w[index]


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


def build_sequences(
    df: pd.DataFrame,
    seq_len: int,
    target_mode: str = "prewarming",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Xs, ys, ws, prewarm_flags = [], [], [], []
    for _, g in df.groupby("Press", sort=False):
        values = g[FEATURE_COLUMNS].to_numpy(np.float32)
        targets = g["target_delta_pt100t"].to_numpy(np.float32)
        is_pw = g["target_is_prewarm"].to_numpy(bool)
        for i in range(seq_len - 1, len(g)):
            if target_mode == "prewarming" and not is_pw[i]:
                continue
            Xs.append(values[i - seq_len + 1 : i + 1])
            ys.append(targets[i])
            weight = 1.0
            if is_pw[i]:
                weight = 20.0
                adtt_calc = float(g["ADTT_calc"].iloc[i])
                est_gap = float(g["est_minus_pt100t"].iloc[i])
                if adtt_calc < -10.0:
                    weight = 35.0
                elif adtt_calc < -2.0:
                    weight = 28.0
                if est_gap > 15.0:
                    weight *= 1.25
            elif g["state_name_norm"].iloc[i] in ("Curing", "Curing_Holding", "Curing_Running"):
                weight = 1.5
            ws.append(weight)
            prewarm_flags.append(is_pw[i])
    if not Xs:
        return (
            np.zeros((0, seq_len, len(FEATURE_COLUMNS)), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=bool),
        )

    return (
        np.asarray(Xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(ws, dtype=np.float32),
        np.asarray(prewarm_flags, dtype=bool),
    )


def weighted_mse(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (weight * (pred - target).pow(2)).mean()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, y_scaler: StandardScaler) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, actual = [], []
    for X, y, _ in loader:
        pred = model(X).cpu().numpy()
        preds.append(pred)
        actual.append(y.cpu().numpy())
    pred_sc = np.concatenate(preds)
    y_sc = np.concatenate(actual)
    pred = y_scaler.inverse_transform(pred_sc.reshape(-1, 1)).ravel()
    y = y_scaler.inverse_transform(y_sc.reshape(-1, 1)).ravel()
    return pred, y


def train_one_model(
    kind: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    w_val: np.ndarray,
    y_scaler: StandardScaler,
    epochs: int,
    batch_size: int,
    lr: float,
) -> Tuple[nn.Module, Dict[str, float]]:
    model = PressRNN(kind, X_train.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    train_loader = DataLoader(SequenceDataset(X_train, y_train, w_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(SequenceDataset(X_val, y_val, w_val), batch_size=batch_size, shuffle=False)

    best_state = None
    best_val = float("inf")
    bad_epochs = 0
    patience = 8

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for X, y, w in train_loader:
            opt.zero_grad()
            loss = weighted_mse(model(X), y, w)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))

        pred, actual = evaluate(model, val_loader, y_scaler)
        val_mae = float(np.mean(np.abs(pred - actual)))
        if val_mae < best_val:
            best_val = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    pred, actual = evaluate(model, val_loader, y_scaler)
    metrics = {
        "val_delta_mae_C": float(np.mean(np.abs(pred - actual))),
        "val_delta_rmse_C": float(np.sqrt(np.mean((pred - actual) ** 2))),
        "val_delta_r2": float(r2_score(actual, pred)),
        "epochs_ran": float(epoch),
    }
    return model, metrics


def train_tree_model(
    kind: str,
    X_train: np.ndarray,
    y_train_raw: np.ndarray,
    w_train: np.ndarray,
    X_val: np.ndarray,
    y_val_raw: np.ndarray,
    pw_val: np.ndarray,
) -> Tuple[object, Dict[str, float]]:
    X_train_last = X_train[:, -1, :]
    X_val_last = X_val[:, -1, :]

    if kind == "HGB":
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.045,
            max_iter=450,
            max_leaf_nodes=31,
            l2_regularization=0.015,
            early_stopping=True,
            random_state=42,
        )
    elif kind == "ExtraTrees":
        model = ExtraTreesRegressor(
            n_estimators=350,
            min_samples_leaf=2,
            max_features=0.85,
            bootstrap=False,
            n_jobs=1,
            random_state=42,
        )
    elif kind == "LocalAnalog":
        model = KNeighborsRegressor(
            n_neighbors=35,
            weights="distance",
            p=2,
        )
    else:
        raise ValueError(kind)

    if kind == "LocalAnalog":
        model.fit(X_train_last, y_train_raw)
    else:
        model.fit(X_train_last, y_train_raw, sample_weight=w_train)
    pred = model.predict(X_val_last)
    metrics = {
        "val_delta_mae_C": float(np.mean(np.abs(pred - y_val_raw))),
        "val_delta_rmse_C": float(np.sqrt(np.mean((pred - y_val_raw) ** 2))),
        "val_delta_r2": float(r2_score(y_val_raw, pred)),
        "epochs_ran": 0.0,
    }
    if pw_val.any():
        metrics["val_prewarm_delta_mae_C"] = float(np.mean(np.abs(pred[pw_val] - y_val_raw[pw_val])))
        metrics["val_prewarm_delta_r2"] = float(r2_score(y_val_raw[pw_val], pred[pw_val]))
    else:
        metrics["val_prewarm_delta_mae_C"] = metrics["val_delta_mae_C"]
        metrics["val_prewarm_delta_r2"] = metrics["val_delta_r2"]
    return model, metrics


def train_thermal_response_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_mode: str,
) -> Tuple[Dict[str, object], Dict[str, float]]:
    train = train_df.copy()
    val = val_df.copy()
    if target_mode == "prewarming":
        train = train[train["target_is_prewarm"]].copy()
        val = val[val["target_is_prewarm"]].copy()

    train_gap = (train["EST_Setpoint"] - train["PT100T"]).to_numpy(float)
    val_gap = (val["EST_Setpoint"] - val["PT100T"]).to_numpy(float)
    train_delta = train["target_delta_pt100t"].to_numpy(float)
    val_delta = val["target_delta_pt100t"].to_numpy(float)

    train_ratio = np.divide(
        train_delta,
        train_gap,
        out=np.zeros_like(train_delta),
        where=np.abs(train_gap) > 0.25,
    )
    train_ratio = np.clip(train_ratio, -0.30, 0.35)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[THERMAL_RESPONSE_FEATURES])
    X_val = scaler.transform(val[THERMAL_RESPONSE_FEATURES])

    weights = np.ones(len(train), dtype=float)
    weights[train["ADTT_calc"].to_numpy(float) < -10.0] = 8.0
    weights[(train["ADTT_calc"].to_numpy(float) >= -10.0) & (train["ADTT_calc"].to_numpy(float) < -2.0)] = 5.0

    estimator = ExtraTreesRegressor(
        n_estimators=450,
        min_samples_leaf=1,
        max_features=0.90,
        bootstrap=False,
        n_jobs=1,
        random_state=52,
    )
    estimator.fit(X_train, train_ratio, sample_weight=weights)

    ratio_pred = np.clip(estimator.predict(X_val), -0.30, 0.35)
    pred_delta = ratio_pred * val_gap
    pred_delta = np.clip(pred_delta, -5.0, 8.0)

    metrics = {
        "val_delta_mae_C": float(np.mean(np.abs(pred_delta - val_delta))),
        "val_delta_rmse_C": float(np.sqrt(np.mean((pred_delta - val_delta) ** 2))),
        "val_delta_r2": float(r2_score(val_delta, pred_delta)),
        "epochs_ran": 0.0,
        "val_prewarm_delta_mae_C": float(np.mean(np.abs(pred_delta - val_delta))),
        "val_prewarm_delta_r2": float(r2_score(val_delta, pred_delta)),
    }
    bundle = {
        "estimator": estimator,
        "thermal_feature_scaler": scaler,
        "thermal_feature_columns": THERMAL_RESPONSE_FEATURES,
    }
    return bundle, metrics


def train_press(
    df_press: pd.DataFrame,
    seq_len: int,
    epochs: int,
    batch_size: int,
    lr: float,
    target_mode: str,
    force_model: str,
) -> Dict[str, object]:
    split_time = df_press["Time_in_secs"].quantile(0.80)
    train_df = df_press[df_press["Time_in_secs"] <= split_time].copy()
    val_df = df_press[df_press["Time_in_secs"] > split_time].copy()
    if len(val_df) < seq_len + 5:
        cut = int(len(df_press) * 0.80)
        train_df = df_press.iloc[:cut].copy()
        val_df = df_press.iloc[cut:].copy()

    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    feature_scaler.fit(train_df[FEATURE_COLUMNS])
    target_scaler.fit(train_df[["target_delta_pt100t"]].to_numpy())

    def scaled_sequences(part: pd.DataFrame):
        part = part.copy()
        part[FEATURE_COLUMNS] = feature_scaler.transform(part[FEATURE_COLUMNS])
        X, y, w, pw = build_sequences(part, seq_len, target_mode=target_mode)
        y = target_scaler.transform(y.reshape(-1, 1)).ravel().astype(np.float32)
        return X, y, w, pw

    X_train, y_train, w_train, _ = scaled_sequences(train_df)
    X_val, y_val, w_val, pw_val = scaled_sequences(val_df)
    _, y_train_raw, _, _ = build_sequences(train_df, seq_len, target_mode=target_mode)
    _, y_val_raw, _, _ = build_sequences(val_df, seq_len, target_mode=target_mode)
    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Not enough rows to build train/validation sequences")

    candidates = {}
    for kind in ("LSTM", "GRU"):
        model, metrics = train_one_model(
            kind, X_train, y_train, w_train, X_val, y_val, w_val, target_scaler, epochs, batch_size, lr
        )
        val_loader = DataLoader(SequenceDataset(X_val, y_val, w_val), batch_size=batch_size, shuffle=False)
        pred_delta, true_delta = evaluate(model, val_loader, target_scaler)
        if pw_val.any():
            metrics["val_prewarm_delta_mae_C"] = float(np.mean(np.abs(pred_delta[pw_val] - true_delta[pw_val])))
            metrics["val_prewarm_delta_r2"] = float(r2_score(true_delta[pw_val], pred_delta[pw_val]))
        else:
            metrics["val_prewarm_delta_mae_C"] = metrics["val_delta_mae_C"]
            metrics["val_prewarm_delta_r2"] = metrics["val_delta_r2"]
        candidates[kind] = {"family": "torch_rnn", "model": model, "metrics": metrics}

    for kind in ("HGB", "ExtraTrees", "LocalAnalog"):
        model, metrics = train_tree_model(kind, X_train, y_train_raw, w_train, X_val, y_val_raw, pw_val)
        candidates[kind] = {"family": "sklearn_delta", "model": model, "metrics": metrics}

    thermal_bundle, thermal_metrics = train_thermal_response_model(train_df, val_df, target_mode)
    candidates["ThermalResponse"] = {
        "family": "thermal_response",
        "model": thermal_bundle,
        "metrics": thermal_metrics,
    }

    if force_model != "auto":
        if force_model not in candidates:
            raise ValueError(f"Unknown forced model {force_model!r}. Available: {sorted(candidates)}")
        best_kind = force_model
    else:
        best_kind = min(
            candidates,
            key=lambda name: (
                candidates[name]["metrics"]["val_prewarm_delta_mae_C"],
                candidates[name]["metrics"]["val_delta_mae_C"],
            ),
        )
    best = candidates[best_kind]
    output = {
        "model_family": best["family"],
        "model_type": best_kind,
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "feature_columns": FEATURE_COLUMNS,
        "seq_len": seq_len,
        "target_mode": target_mode,
        "metrics": {k: v["metrics"] for k, v in candidates.items()},
        "selected_metrics": best["metrics"],
    }
    prewarm_memory = df_press[df_press["target_is_prewarm"]].copy()
    output["prewarm_memory"] = prewarm_memory[
        [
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
            "target_delta_pt100t",
        ]
    ].reset_index(drop=True)
    if best["family"] == "torch_rnn":
        output["state_dict"] = best["model"].state_dict()
    elif best["family"] == "sklearn_delta":
        output["estimator"] = best["model"]
    else:
        output.update(best["model"])
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument(
        "--target-mode",
        choices=["prewarming", "all"],
        default="prewarming",
        help="prewarming trains only prewarming next-step targets while still using earlier states as history.",
    )
    parser.add_argument(
        "--force-model",
        choices=["auto", "LSTM", "GRU", "HGB", "ExtraTrees", "LocalAnalog", "ThermalResponse"],
        default="auto",
        help="Use auto normally. LocalAnalog is often best when similar historical prewarming shapes should be copied.",
    )
    parser.add_argument(
        "--keep-suspicious-prewarming",
        action="store_true",
        help="Keep abnormal PT100_State=4 blocks in training. Default is to filter clear sensor/state anomalies.",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    print(f"Loading {csv_path}")
    raw = pd.read_csv(csv_path)
    df = add_features(raw)
    if not args.keep_suspicious_prewarming:
        df = drop_suspicious_prewarming_targets(df)
    print(f"Rows after feature build: {len(df):,}")
    print("Training objective: predict next PT100T delta from history, always including EST_Setpoint.")
    print(f"Target mode: {args.target_mode}")
    print(f"Model selection: {args.force_model}")

    artifact = {
        "version": 1,
        "description": "Phase 1 virtual press model: supervised PT100T replica from EST_Setpoint and state history.",
        "state_code_by_name": STATE_CODE_BY_NAME,
        "feature_columns": FEATURE_COLUMNS,
        "seq_len": args.seq_len,
        "press_models": {},
    }

    for press, df_press in df.groupby("Press", sort=True):
        print(f"\n=== Training {press} ({len(df_press):,} rows) ===")
        artifact["press_models"][press] = train_press(
            df_press.reset_index(drop=True),
            seq_len=args.seq_len,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            target_mode=args.target_mode,
            force_model=args.force_model,
        )
        selected = artifact["press_models"][press]["model_type"]
        metrics = artifact["press_models"][press]["selected_metrics"]
        print(f"Selected {selected}: {json.dumps(metrics, indent=2)}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(artifact, f)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()