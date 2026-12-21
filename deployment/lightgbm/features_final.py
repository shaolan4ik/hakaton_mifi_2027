"""Пайплайн финальных 12 признаков MarketScreener (инференс).

Функции:
    compute_features_final(window_64) -> np.ndarray (12,)
    compute_features_symbol(g) -> pd.DataFrame (43 колонки)  # внутренняя
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

WINDOW_SIZE = 64
EPS = 1e-12
SQRT10 = np.sqrt(10.0)

FEATURE_COLS_FINAL = [
    "std_60",
    "mean_close_rel_64",
    "std_15",
    "max_runup_64",
    "r1",
    "sign_changes_60",
    "mean_body_5",
    "kurt_60",
    "mean_range_15",
    "dist_low_30",
    "r63",
    "slope_norm_64"
]

def compute_features_symbol(g: pd.DataFrame) -> pd.DataFrame:
    """43 безразмерных причинных признака для одного символа (A–J).

    Возвращает DataFrame с колонками в порядке FEATURE_COLS_43.
    NaN на warmup не заполняются (отфильтруются при сборке X);
    fillna(0) только для skew_60, kurt_60, autocorr1_60.
    """
    close = g["close"].to_numpy(dtype=np.float64)
    high = g["high"].to_numpy(dtype=np.float64)
    low = g["low"].to_numpy(dtype=np.float64)
    open_ = g["open"].to_numpy(dtype=np.float64)
    vol = g["volume"].to_numpy(dtype=np.float64)
    n = len(g)

    log_close = np.log(close + EPS)

    def lag_ret(k: int) -> np.ndarray:
        out = np.full(n, np.nan)
        if n > k:
            out[k:] = log_close[k:] - log_close[:-k]
        return out

    r1 = lag_ret(1)
    r5, r10, r30, r60, r63 = (lag_ret(k) for k in (5, 10, 30, 60, 63))
    accel_5, accel_10 = r5 - r1, r10 - r5

    abs_diff = np.abs(np.diff(close, prepend=np.nan))
    s_abs = pd.Series(abs_diff)
    er_10 = np.full(n, np.nan)
    er_30 = np.full(n, np.nan)
    if n > 10:
        er_10[10:] = (np.abs(close[10:] - close[:-10]) /
                      (s_abs.rolling(10, min_periods=10).sum().to_numpy()[10:] + EPS))
    if n > 30:
        er_30[30:] = (np.abs(close[30:] - close[:-30]) /
                      (s_abs.rolling(30, min_periods=30).sum().to_numpy()[30:] + EPS))

    s_r1 = pd.Series(r1)
    std_15 = s_r1.rolling(15, min_periods=15).std().to_numpy()
    std_60 = s_r1.rolling(60, min_periods=60).std().to_numpy()
    vol_ratio = std_15 / (std_60 + EPS)

    hmax60 = pd.Series(high).rolling(60, min_periods=60).max().to_numpy()
    lmin60 = pd.Series(low).rolling(60, min_periods=60).min().to_numpy()
    range_pos_60 = (close - lmin60) / (hmax60 - lmin60 + EPS)

    hmax30 = pd.Series(high).rolling(30, min_periods=30).max().to_numpy()
    lmin30 = pd.Series(low).rolling(30, min_periods=30).min().to_numpy()
    dist_high_30 = (close - hmax30) / (close + EPS)
    dist_low_30 = (close - lmin30) / (close + EPS)

    vmean30 = pd.Series(vol).rolling(30, min_periods=30).mean().to_numpy()
    vol_rel_30 = vol / (vmean30 + EPS)

    logv = np.log1p(vol)
    s_logv = pd.Series(logv)
    vol_z_30 = ((logv - s_logv.rolling(30, min_periods=30).mean().to_numpy()) /
                (s_logv.rolling(30, min_periods=30).std().to_numpy() + EPS))

    is_zero_volume = (vol == 0).astype(np.float64)

    body = (close - open_) / (open_ + EPS)
    mean_body_5 = pd.Series(body).rolling(5, min_periods=5).mean().to_numpy()
    rng = (high - low) / (close + EPS)
    mean_range_15 = pd.Series(rng).rolling(15, min_periods=15).mean().to_numpy()
    bull = (close > open_).astype(np.float64)
    bull_frac_15 = pd.Series(bull).rolling(15, min_periods=15).mean().to_numpy()

    diff = np.diff(close, prepend=np.nan)
    ag = pd.Series(np.where(diff > 0, diff, 0.0)).rolling(14, min_periods=14).mean().to_numpy()
    al = pd.Series(np.where(diff < 0, -diff, 0.0)).rolling(14, min_periods=14).mean().to_numpy()
    rsi_14 = 100.0 - 100.0 / (1.0 + ag / (al + EPS))

    dt = pd.to_datetime(g["timestamp"], unit="ms", utc=True)
    hour = dt.dt.hour.to_numpy()
    wd = dt.dt.day_of_week.to_numpy()
    hour_sin = np.sin(2.0 * np.pi * hour / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hour / 24.0)
    is_weekend = (wd >= 5).astype(np.float64)

    zret_10 = r10 / (std_60 * SQRT10 + EPS)
    range_vol_60_30 = range_pos_60 * vol_rel_30
    high_eq_low = (high == low).astype(np.float64)
    open_eq_close = (open_ == close).astype(np.float64)

    prev_max60 = pd.Series(close).rolling(60, min_periods=60).max().shift(1).to_numpy()
    prev_min60 = pd.Series(close).rolling(60, min_periods=60).min().shift(1).to_numpy()
    new_high_60 = (close > prev_max60).astype(np.float64)
    new_low_60 = (close < prev_min60).astype(np.float64)

    # оконная динамика (раздел J)
    wf = _window_features(close, high, low, n)

    skew_60 = s_r1.rolling(60, min_periods=60).skew().to_numpy()
    kurt_60 = s_r1.rolling(60, min_periods=60).kurt().to_numpy()
    autocorr1_60 = s_r1.rolling(60, min_periods=60).corr(s_r1.shift(1)).to_numpy()

    strict_flip = np.full(n, np.nan)
    if n > 1:
        strict_flip[1:] = ((r1[1:] * r1[:-1]) < 0).astype(np.float64)
    sign_changes_60 = pd.Series(strict_flip).rolling(60, min_periods=60).mean().to_numpy()

    df = pd.DataFrame({
        # A
        "r1": r1, "r5": r5, "r10": r10, "r30": r30, "r60": r60,
        "accel_5": accel_5, "accel_10": accel_10,
        "er_10": er_10, "er_30": er_30,
        # B
        "std_15": std_15, "std_60": std_60, "vol_ratio": vol_ratio,
        # C
        "range_pos_60": range_pos_60,
        "dist_high_30": dist_high_30, "dist_low_30": dist_low_30,
        # D
        "vol_rel_30": vol_rel_30, "vol_z_30": vol_z_30,
        "is_zero_volume": is_zero_volume,
        # E
        "mean_body_5": mean_body_5, "mean_range_15": mean_range_15,
        "bull_frac_15": bull_frac_15,
        # F
        "rsi_14": rsi_14,
        # G
        "hour_sin": hour_sin, "hour_cos": hour_cos, "is_weekend": is_weekend,
        # H
        "zret_10": zret_10, "range_vol_60_30": range_vol_60_30,
        # I
        "high_eq_low": high_eq_low, "open_eq_close": open_eq_close,
        "new_high_60": new_high_60, "new_low_60": new_low_60,
        # J
        "r63": r63,
        "mean_close_rel_64": wf["mean_close_rel_64"],
        "slope_norm_64": wf["slope_norm_64"],
        "tmax_pos_64": wf["tmax_pos_64"],
        "tmin_pos_64": wf["tmin_pos_64"],
        "max_dd_64": wf["max_dd_64"],
        "max_runup_64": wf["max_runup_64"],
        "skew_60": skew_60, "kurt_60": kurt_60,
        "autocorr1_60": autocorr1_60,
        "sign_changes_60": sign_changes_60,
        "frac_above_mean_64": wf["frac_above_mean_64"],
    }, index=g.index)

    for col in ("skew_60", "kurt_60", "autocorr1_60"):
        df[col] = df[col].fillna(0.0)

    return df[FEATURE_COLS_43]


def compute_features_final(window: pd.DataFrame) -> np.ndarray:
    """12 финальных признаков для последнего бара окна (64x6)."""
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(window.columns)
    assert not missing, f"Нет колонок: {missing}"
    assert len(window) >= WINDOW_SIZE, f"Нужно >= {WINDOW_SIZE} строк"
    g = window.tail(WINDOW_SIZE).reset_index(drop=True)
    f = compute_features_symbol(g)
    vec = f.iloc[-1][FEATURE_COLS_FINAL].to_numpy(dtype=np.float32)
    assert not np.isnan(vec).any(), f"NaN: {vec}"
    assert not np.isinf(vec).any(), f"Inf: {vec}"
    return vec


# Restored verbatim from the executed training notebook.
def _window_features(close: np.ndarray, high: np.ndarray,
                     low: np.ndarray, n: int) -> dict:
    """Оконная динамика на 64 барах (раздел J, 12 признаков)."""
    W = WINDOW_SIZE
    out = {
        "mean_close_rel_64": np.full(n, np.nan),
        "frac_above_mean_64": np.full(n, np.nan),
        "slope_norm_64": np.full(n, np.nan),
        "tmax_pos_64": np.full(n, np.nan),
        "tmin_pos_64": np.full(n, np.nan),
        "max_dd_64": np.full(n, np.nan),
        "max_runup_64": np.full(n, np.nan),
    }
    if n < W:
        return out

    w_close = sliding_window_view(close, W)
    w_high = sliding_window_view(high, W)
    w_low = sliding_window_view(low, W)

    # mean_close_rel_64
    mean_close_64 = pd.Series(close).rolling(W, min_periods=W).mean().to_numpy()
    out["mean_close_rel_64"] = mean_close_64 / (close + EPS) - 1.0

    # frac_above_mean_64
    w_mean = w_close.mean(axis=1, keepdims=True)
    out["frac_above_mean_64"][W - 1:] = (w_close > w_mean).mean(axis=1)

    # slope_norm_64
    x = np.arange(W)
    x_c = x - x.mean()
    y_c = w_close - w_close.mean(axis=1, keepdims=True)
    slope = (y_c * x_c).sum(axis=1) / (x_c ** 2).sum()
    close_end = w_close[:, -1]
    out["slope_norm_64"][W - 1:] = slope * W / (close_end + EPS)

    # позиции экстремумов
    out["tmax_pos_64"][W - 1:] = w_high.argmax(axis=1) / (W - 1)
    out["tmin_pos_64"][W - 1:] = w_low.argmin(axis=1) / (W - 1)

    # max_dd_64, max_runup_64
    cm = np.maximum.accumulate(w_close, axis=1)
    out["max_dd_64"][W - 1:] = ((cm - w_close) / (cm + EPS)).max(axis=1)
    cm_min = np.minimum.accumulate(w_close, axis=1)
    out["max_runup_64"][W - 1:] = ((w_close - cm_min) / (cm_min + EPS)).max(axis=1)

    return out

FEATURE_COLS_43 = [
    # A
    "r1", "r5", "r10", "r30", "r60",
    "accel_5", "accel_10", "er_10", "er_30",
    # B
    "std_15", "std_60", "vol_ratio",
    # C
    "range_pos_60", "dist_high_30", "dist_low_30",
    # D
    "vol_rel_30", "vol_z_30", "is_zero_volume",
    # E
    "mean_body_5", "mean_range_15", "bull_frac_15",
    # F
    "rsi_14",
    # G
    "hour_sin", "hour_cos", "is_weekend",
    # H
    "zret_10", "range_vol_60_30",
    # I
    "high_eq_low", "open_eq_close", "new_high_60", "new_low_60",
    # J
    "r63", "mean_close_rel_64", "slope_norm_64",
    "tmax_pos_64", "tmin_pos_64",
    "max_dd_64", "max_runup_64",
    "skew_60", "kurt_60", "autocorr1_60",
    "sign_changes_60", "frac_above_mean_64",
]
