
import os
import typing
import joblib
import numpy as np
import pandas as pd
from dataclasses import dataclass
from joblib import Parallel, delayed
import warnings

# Scipy imports
from scipy import stats
from scipy.stats import entropy
from scipy.signal import welch, get_window

# Scikit-learn imports
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFE
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA

# GBDT libs
import xgboost as xgb

# Statsmodels imports
from statsmodels.stats.diagnostic import breaks_cusumolsresid
from statsmodels.regression.linear_model import OLS

try:
    from statsmodels.tools.sm_exceptions import InterpolationWarning
    warnings.simplefilter("ignore", InterpolationWarning)
except Exception:
    pass

# Dependencies 
from numpy.lib.stride_tricks import sliding_window_view


# Utilities (Complete Set)

def _safe_num(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    x[~np.isfinite(x)] = np.nan
    return x

def _prune_dead_features(X: np.ndarray, nan_thresh: float = 0.98) -> tuple[np.ndarray, np.ndarray]:
    m, n = X.shape
    keep = np.ones(n, dtype=bool)
    for j in range(n):
        col = X[:, j]
        nan_frac = np.mean(~np.isfinite(col))
        if nan_frac > nan_thresh:
            keep[j] = False
            continue
        finite = col[np.isfinite(col)]
        if finite.size == 0 or np.allclose(finite, finite[0]):
            keep[j] = False
    return X[:, keep], keep

def _acf_lag1(z: np.ndarray) -> float:
    z = np.asarray(z, float).ravel()
    n = z.size
    if n < 3 or np.allclose(z, z[0]): return np.nan
    m = z.mean()
    xc = z - m
    c0 = float(np.dot(xc, xc) / n)
    if c0 == 0: return np.nan
    c1 = float(np.dot(xc[:-1], xc[1:]) / (n - 1))
    return c1 / c0

def _stationarity_tests(z: np.ndarray, enabled: bool = True) -> dict[str, float]:
    out = dict(adf_p=np.nan, kpss_p=np.nan, pp_p=np.nan,
               adf_score=0.5, kpss_score=0.5, pp_score=0.5,
               valid_adf=0.0, valid_kpss=0.0, valid_pp=0.0)
    if not enabled: return out
    _adf = _kpss = _pp = None
    try:
        from statsmodels.tsa.stattools import adfuller as _adf, kpss as _kpss
        try:
            from statsmodels.tsa.stattools import phillips_perron as _pp
        except Exception:
            _pp = None
    except Exception:
        pass
    z = np.asarray(z, float).ravel()
    n = z.size
    if n < 8 or np.allclose(z, z[0]): return out
    if _adf is not None:
        try:
            _, p, *_ = _adf(z, autolag='AIC')
            p = float(p) if p is not None else np.nan
            out['adf_p'] = p
            if np.isfinite(p): out['adf_score'], out['valid_adf'] = float(1.0 - np.clip(p,0,1)), 1.0
        except Exception: pass
    if _kpss is not None:
        try:
            import warnings as _w
            with _w.catch_warnings():
                _w.simplefilter("ignore")
                _, p, *_ = _kpss(z, regression='c', nlags='auto')
            p = float(p)
            out['kpss_p'] = p
            if np.isfinite(p): out['kpss_score'], out['valid_kpss'] = float(np.clip(p,0,1)), 1.0
        except Exception: pass
    if _pp is not None:
        try:
            _, p, *_ = _pp(z)
            p = float(p)
            out['pp_p'] = p
            if np.isfinite(p): out['pp_score'], out['valid_pp'] = float(1.0 - np.clip(p,0,1)), 1.0
        except Exception: pass
    return out

def _energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    m, n = len(x), len(y)
    if m < 2 or n < 2: return np.nan
    xy = np.abs(x[:, None] - y[None, :]).mean()
    xx = np.abs(x[:, None] - x[None, :]).sum() / (m * (m - 1))
    yy = np.abs(y[:, None] - y[None, :]).sum() / (n * (n - 1))
    val = 2.0 * xy - xx - yy
    return float(max(0.0, val))

def _energy_distance_norm(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    val = _energy_distance(x, y)
    if not np.isfinite(val): return np.nan
    pooled = np.concatenate([np.asarray(x, float).ravel(), np.asarray(y, float).ravel()])
    mad = np.median(np.abs(pooled - np.median(pooled)))
    if not np.isfinite(mad) or mad <= eps: return np.nan
    return float(val / (mad + eps))

def _spectral_flatness_raw(z: np.ndarray) -> float:
    z = np.asarray(z, float).ravel()
    n = z.size
    if n < 8 or np.allclose(z, z[0]): return np.nan
    t = np.arange(n)
    try:
        slope, intercept, *_ = stats.theilslopes(z, t)
        zr = z - (intercept + slope * t)
    except Exception:
        zr = z - np.mean(z)
    w = np.hanning(n)
    zc = (zr - np.mean(zr)) * w
    spec = np.fft.rfft(zc)
    power = (spec.real**2 + spec.imag**2) / n
    power = power[1:]
    if power.size == 0 or np.any(~np.isfinite(power)) or np.any(power <= 0): return np.nan
    gm = float(np.exp(np.mean(np.log(power))))
    am = float(np.mean(power))
    if am <= 0 or not np.isfinite(gm): return np.nan
    return float(gm / am)

def _length_feats(nA: int, nB: int, acf1A: float, acf1B: float) -> list[float]:
    len_min = float(min(nA, nB)); len_max = float(max(nA, nB))
    len_ratio = float(nB / nA) if nA > 0 else np.nan
    log_lenA = np.log(nA) if nA > 0 else np.nan
    log_lenB = np.log(nB) if nB > 0 else np.nan
    sqrt_lenA = np.sqrt(nA) if nA > 0 else np.nan
    sqrt_lenB = np.sqrt(nB) if nB > 0 else np.nan
    def neff(n, rho):
        if not np.isfinite(rho) or n <= 1: return np.nan
        if abs(rho) >= 1: return 1.0
        return float(n * (1.0 - rho) / (1.0 + rho))
    n_eff_A = neff(nA, acf1A); n_eff_B = neff(nB, acf1B)
    return [len_min, len_max, len_ratio, log_lenA, log_lenB, sqrt_lenA, sqrt_lenB, n_eff_A, n_eff_B]

def _position_feats(x: np.ndarray) -> list[float]:
    x = np.asarray(x, float).ravel(); n = len(x)
    if n == 0: return [np.nan]*6
    idx_max = int(np.nanargmax(x)); idx_min = int(np.nanargmin(x))
    pos_max = (idx_max + 1) / n; pos_min = (idx_min + 1) / n
    if n >= 2:
        dx = np.diff(x); j = int(np.nanargmax(np.abs(dx))); bigjump_pos = (j + 1) / n
        s = np.sign(dx)
        if len(s) >= 2:
            changes = (s[1:] * s[:-1]) < 0
            rate_signchg = float(np.mean(changes))
        else: rate_signchg = np.nan
    else:
        bigjump_pos = np.nan; rate_signchg = np.nan
    xc = x - np.nanmean(x); cs = np.nancumsum(xc)
    k = int(np.nanargmax(np.abs(cs))) if n > 0 else 0
    cusum_peak_pos = k / n
    med = np.nanmedian(x); sgn = np.sign(x - med)
    cross_idx = np.where(sgn[1:] * sgn[:-1] < 0)[0]
    medcross_pos = (cross_idx[0] + 1) / n if cross_idx.size else np.nan
    return [pos_max, pos_min, bigjump_pos, cusum_peak_pos, medcross_pos, rate_signchg]

def _trend_curvature_feats(x: np.ndarray) -> list[float]:
    x = np.asarray(x, float).ravel(); n = len(x)
    if n < 5: return [np.nan, np.nan]
    t = np.arange(n, dtype=float)
    X = np.column_stack([np.ones(n), t, t*t])
    try:
        beta, *_ = np.linalg.lstsq(X, x, rcond=None)
        slope, curv = float(beta[1]), float(beta[2])
    except Exception:
        slope, curv = np.nan, np.nan
    return [slope, curv]

def _rolling_var_slope(x: np.ndarray, win_frac: float = 0.2) -> float:
    x = np.asarray(x, float).ravel(); n = len(x)
    if n < 10: return np.nan
    w = max(5, int(n * win_frac)); w = min(w, n - 1)
    rv = pd.Series(x).rolling(w, min_periods=w).var(ddof=1).to_numpy()
    mask = np.isfinite(rv); t = np.arange(n)[mask]; y = rv[mask]
    if t.size < 3: return np.nan
    a, _ = np.polyfit(t, y, 1)
    return float(a)

def _ewm_contrast(x: np.ndarray, alpha: float = 0.2) -> float:
    x = np.asarray(x, float).ravel()
    if len(x) < 3: return np.nan
    s = pd.Series(x); ew = s.ewm(alpha=alpha, adjust=False).mean().iloc[-1]
    mu = float(np.nanmean(x))
    return float(ew - mu)

def _run_feats(x: np.ndarray) -> list[float]:
    x = np.asarray(x, float).ravel(); n = len(x)
    if n < 3: return [np.nan, np.nan]
    dx = np.diff(x); s = np.sign(dx)
    longest = cur = 1
    for i in range(1, len(s)):
        if s[i] == s[i-1] and s[i] != 0: cur += 1
        else: longest = max(longest, cur); cur = 1
    longest = max(longest, cur)
    longest_norm = longest / max(1, len(s))
    frac_pos = np.mean(s > 0) if np.isfinite(s).all() else np.nan
    return [float(longest_norm), float(frac_pos)]

def _spectral_centroid(z: np.ndarray) -> float:
    z = np.asarray(z, float).ravel(); n = len(z)
    if n < 8 or np.allclose(z, z[0]): return np.nan
    zc = z - np.nanmean(z)
    spec = np.fft.rfft(zc); p = (spec.real**2 + spec.imag**2)[1:]
    if p.size == 0 or not np.isfinite(p).all() or np.sum(p) <= 0: return np.nan
    freqs = np.fft.rfftfreq(n, d=1.0)[1:]
    c = float(np.sum(freqs * p) / np.sum(p))
    return float(c / 0.5)

def _lin_slope(y: np.ndarray) -> float:
    y = np.asarray(y, float)
    mask = np.isfinite(y)
    if mask.sum() < 3: return np.nan
    t = np.arange(mask.sum(), dtype=float); yy = y[mask]
    a, _ = np.polyfit(t, yy, 1)
    return float(a)

def _summarize_series(y: np.ndarray) -> list[float]:
    y = np.asarray(y, float)
    if y.size == 0 or not np.isfinite(y).any(): return [np.nan]*6
    m = float(np.nanmean(y))
    s = float(np.nanstd(y, ddof=1)) if np.isfinite(y).sum() > 1 else np.nan
    sl = _lin_slope(y)
    mx = float(np.nanmax(y)); mn = float(np.nanmin(y))
    yf = y[np.isfinite(y)]; df = float(yf[-1] - yf[0]) if yf.size >= 2 else np.nan
    return [m, s, sl, mx, mn, df]

def _rolling_apply(x: np.ndarray, w: int, fn, *, step: int = 4) -> np.ndarray:
    x = np.asarray(x, float).ravel()
    if w < 3 or x.size < w: return np.array([], dtype=float)
    wins = sliding_window_view(x, w)
    if step > 1:
        wins = wins[::step]
    out = []
    for win in wins:
        try: out.append(fn(win))
        except Exception: out.append(np.nan)
    return np.asarray(out, dtype=float)

def _win_mean(win): return float(np.nanmean(win))
def _win_var(win):
    win = np.asarray(win, float)
    if win.size < 2: return np.nan
    return float(np.nanvar(win, ddof=1))
def _win_logvar(win):
    v = _win_var(win)
    return float(np.log(v)) if np.isfinite(v) and v > 0 else np.nan
def _win_acf1(win): return _acf_lag1(win)
def _win_qspread(win):
    win = np.asarray(win, float)
    if win.size < 2: return np.nan
    q10, q90 = np.nanpercentile(win, [10, 90])
    return float(q90 - q10)

def _rate_below(xs: np.ndarray, thr: float) -> float:
    xs = np.asarray(xs, float)
    if xs.size == 0 or not np.isfinite(xs).any(): return np.nan
    return float(np.mean(xs < thr))

def _rolling_feature_block(x: np.ndarray, win_frac: float = None, do_tests: bool = False) -> dict[str, list[float]]:
    if win_frac is None:
        win_frac = 0.33

    x = np.asarray(x, float).ravel(); n = len(x)
    if n < 10:
        empty = [np.nan]*6
        return {
            "roll_mean": empty, "roll_var": empty, "roll_logvar": empty,
            "roll_acf1": empty, "roll_qspread": empty,
            "rate_kpss_sig": [np.nan]
        }
    w = max(5, int(n * win_frac)); w = min(w, n - 1); w = max(w, 5)
    step = 4
    r_mean   = _rolling_apply(x, w, _win_mean, step=step)
    r_var    = _rolling_apply(x, w, _win_var, step=step)
    r_logvar = _rolling_apply(x, w, _win_logvar, step=step)
    r_acf1   = _rolling_apply(x, w, _win_acf1, step=step)
    r_qspr   = _rolling_apply(x, w, _win_qspread, step=step)

    out = {
        "roll_mean":        _summarize_series(r_mean),
        "roll_var":         _summarize_series(r_var),
        "roll_logvar":      _summarize_series(r_logvar),
        "roll_acf1":        _summarize_series(r_acf1),
        "roll_qspread":     _summarize_series(r_qspr),
        "rate_kpss_sig":    [np.nan],
    }
    if do_tests:
        try:
            r_kpss_p = _rolling_apply(x, w, lambda win: _stationarity_tests(win, enabled=True).get("kpss_p", np.nan), step=step)
            out["rate_kpss_sig"] = [_rate_below(r_kpss_p, 0.05)]
        except Exception:
            pass
    return out

def _psd_welch(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(z, float).ravel(); n = z.size
    if n < 16 or np.allclose(z, z[0]): return np.array([]), np.array([])
    t = np.arange(n)
    try:
        slope, intercept, *_ = stats.theilslopes(z, t)
        zr = z - (intercept + slope * t)
    except Exception:
        zr = z - np.nanmean(z)
    nperseg = int(2 ** np.clip(np.round(np.log2(max(16, n // 4))), 4, 12))
    nperseg = min(nperseg, n); nperseg = max(nperseg, 16)
    noverlap = int(0.5 * nperseg)
    win = get_window('hann', nperseg, fftbins=True)
    f, P = welch(zr, fs=1.0, window=win, nperseg=nperseg, noverlap=noverlap,
                 detrend=False, nfft=None, return_onesided=True, scaling='density')
    if f.size > 0 and f[0] == 0.0:
        f, P = f[1:], P[1:]
    if f.size == 0 or not np.isfinite(P).any() or np.all(P <= 0):
        return np.array([]), np.array([])
    return f, np.maximum(P, 0.0)

def _spec_norm(P: np.ndarray, eps: float = 1e-18) -> np.ndarray:
    P = np.asarray(P, float)
    s = np.nansum(P)
    if not np.isfinite(s) or s <= eps: return np.array([])
    return P / s

def _safe_log(x: np.ndarray, eps: float = 1e-18) -> np.ndarray:
    x = np.asarray(x, float); return np.log(np.clip(x, eps, None))

def _band_edges() -> list[tuple[float, float]]:
    return [(0.00, 0.08), (0.08, 0.20), (0.20, 0.35), (0.35, 0.50)]

def _band_powers(f: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if f.size == 0: return np.array([]), np.array([])
    bands = _band_edges(); bp, bf = [], []
    total = np.trapz(P, f)
    if not np.isfinite(total) or total <= 0: return np.array([]), np.array([])
    for lo, hi in bands:
        mask = (f >= lo) & (f < hi)
        pwr = np.trapz(P[mask], f[mask]) if mask.any() else 0.0
        bp.append(float(pwr)); bf.append(float(pwr / total))
    return np.asarray(bp), np.asarray(bf)

def _spec_rolloff(f: np.ndarray, Pn: np.ndarray, q: float) -> float:
    if f.size == 0 or Pn.size == 0: return np.nan
    c = np.cumsum(Pn); idx = np.searchsorted(c, q, side='left')
    if idx >= f.size: idx = f.size - 1
    return float(f[idx] / 0.5)

def _spec_entropy(Pn: np.ndarray) -> float:
    if Pn.size == 0: return np.nan
    H = -np.nansum(Pn * _safe_log(Pn)); Hmax = np.log(Pn.size)
    return float(H / Hmax) if Hmax > 0 else np.nan

def _spec_moments(f: np.ndarray, Pn: np.ndarray) -> tuple[float, float, float, float]:
    if f.size == 0 or Pn.size == 0: return (np.nan, np.nan, np.nan, np.nan)
    fn = f / 0.5
    mu = np.nansum(fn * Pn)
    var = np.nansum(((fn - mu) ** 2) * Pn)
    std = np.sqrt(var) if var > 0 else 0.0
    if std == 0: return (float(mu), 0.0, np.nan, np.nan)
    skew = float(np.nansum(((fn - mu) ** 3) * Pn) / (std ** 3))
    kurt = float(np.nansum(((fn - mu) ** 4) * Pn) / (std ** 4))
    return (float(mu), float(std), skew, kurt)

def _spec_slope(f: np.ndarray, P: np.ndarray) -> float:
    if f.size < 5: return np.nan
    mask = (f > 0.02) & (f < 0.45) & np.isfinite(P) & (P > 0)
    if not mask.any(): return np.nan
    xf = _safe_log(f[mask]); yf = _safe_log(P[mask])
    if xf.size < 3: return np.nan
    a, _ = np.polyfit(xf, yf, 1)
    return float(-a)

def _spec_peaks(f: np.ndarray, P: np.ndarray, min_prom: float = 0.0) -> tuple[float, float, float, float]:
    if f.size < 5 or not np.isfinite(P).any(): return (np.nan, np.nan, np.nan, 0.0)
    med = np.nanmedian(P); thr = med if np.isfinite(med) else 0.0
    idx = np.where((P[1:-1] > P[:-2]) & (P[1:-1] > P[2:]))[0] + 1
    if idx.size == 0: return (np.nan, np.nan, np.nan, 0.0)
    prom = P[idx] - thr; keep = prom > max(min_prom, 0.0)
    idx = idx[keep]; prom = prom[keep]
    if idx.size == 0: return (np.nan, np.nan, np.nan, 0.0)
    k_top = int(idx[np.argmax(prom)])
    peak_freq_norm = float(f[k_top] / 0.5)
    peak_height_rel = float(P[k_top] / (thr + 1e-18))
    half = (P[k_top] + thr) / 2.0
    l = k_top
    while l > 0 and P[l] > half: l -= 1
    r = k_top
    while r < (P.size - 1) and P[r] > half: r += 1
    width_bins = float(max(1, r - l)); count = float(idx.size)
    return (peak_freq_norm, peak_height_rel, width_bins, count)

def _spec_compare_AB(fA: np.ndarray, PA: np.ndarray, fB: np.ndarray, PB: np.ndarray) -> tuple[float, float, float]:
    if fA.size == 0 or fB.size == 0: return (np.nan, np.nan, np.nan)
    f = np.unique(np.concatenate([fA, fB]))
    PAi = np.interp(f, fA, PA, left=0.0, right=0.0)
    PBi = np.interp(f, fB, PB, left=0.0, right=0.0)
    pA = _spec_norm(PAi); pB = _spec_norm(PBi)
    if pA.size == 0 or pB.size == 0: return (np.nan, np.nan, np.nan)
    l1 = float(np.nansum(np.abs(pA - pB)))
    denom = np.linalg.norm(pA) * np.linalg.norm(pB)
    cos = float(np.dot(pA, pB) / denom) if denom > 0 else np.nan
    kl = float(np.nansum(pA * (_safe_log(pA) - _safe_log(pB))) + np.nansum(pB * (_safe_log(pB) - _safe_log(pA))))
    return (l1, cos, kl)

def _cp_boundary_index(nA: int, nB: int) -> int:
    return int(max(0, min(nA, nA + nB)))

def _scan_splits_range(n: int, min_seg: int) -> np.ndarray:
    if n < 2 * min_seg: return np.array([], dtype=int)
    return np.arange(min_seg, n - min_seg + 1, dtype=int)

@dataclass
class RFFConfig:
    omega: np.ndarray; b: np.ndarray; sigma: float

def _rff_setup(D=256, sigma=1.0, seed=13) -> RFFConfig:
    rng = np.random.default_rng(seed)
    omega = rng.normal(0.0, 1.0 / sigma, size=D)
    b = rng.uniform(0.0, 2.0 * np.pi, size=D)
    return RFFConfig(omega=omega, b=b, sigma=sigma)

def _rff_mean_features(x: np.ndarray, cfg: RFFConfig) -> np.ndarray:
    if x.size == 0: return np.zeros_like(cfg.omega)
    return np.cos(np.outer(x, cfg.omega) + cfg.b).mean(axis=0) * np.sqrt(2.0 / cfg.omega.size)

def _mmd2_rff(A: np.ndarray, B: np.ndarray, cfg: RFFConfig) -> float:
    d = _rff_mean_features(A, cfg) - _rff_mean_features(B, cfg)
    return float(np.dot(d, d))

def _ks(A: np.ndarray, B: np.ndarray) -> float:
    return float(stats.ks_2samp(A, B, method="asymp").statistic)

def _wasserstein(A: np.ndarray, B: np.ndarray) -> float:
    return float(stats.wasserstein_distance(A, B))

def _quantile_diffs(A: np.ndarray, B: np.ndarray, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> np.ndarray:
    return np.abs(np.quantile(B, qs) - np.quantile(A, qs))

def _arp_lr_stat(A: np.ndarray, B: np.ndarray, p: int = 10) -> float:
    def _ar_ll(x, p):
        x = np.asarray(x, float).ravel(); n = x.size
        if n <= p + 1: return -np.inf
        y = x[p:]; X = np.column_stack([np.ones(n - p)] + [x[p - i:-i] for i in range(1, p + 1)])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        s2 = float((resid @ resid) / (n - p)); s2 = max(s2, 1e-12)
        return -0.5 * (n - p) * (np.log(2 * np.pi * s2) + 1.0)
    x_all = np.concatenate([A, B])
    ll_all = _ar_ll(x_all, p); ll_A = _ar_ll(A, p); ll_B = _ar_ll(B, p)
    if not np.isfinite(ll_all) or not np.isfinite(ll_A) or not np.isfinite(ll_B): return 0.0
    LR = 2.0 * ((ll_A + ll_B) - ll_all)
    return max(0.0, float(LR))

def _chow_mean_test(A: np.ndarray, B: np.ndarray) -> float:
    n1, n2 = len(A), len(B)
    if n1 < 2 or n2 < 2: return np.nan
    mean_A, mean_B = np.mean(A), np.mean(B)
    var_A, var_B = np.var(A, ddof=1), np.var(B, ddof=1)
    pooled_var = ((n1-1)*var_A + (n2-1)*var_B) / (n1 + n2 - 2)
    if pooled_var <= 0: return np.nan
    t_stat = (mean_A - mean_B) / np.sqrt(pooled_var * (1/n1 + 1/n2))
    df = n1 + n2 - 2
    p_value = stats.t.cdf(-abs(t_stat), df) * 2
    return -np.log(max(p_value, 1e-10))

def _cusum_test(z: np.ndarray) -> float:
    n = len(z)
    if n < 3: return np.nan
    t = np.arange(n)
    model = OLS(z, np.column_stack([np.ones(n), t])).fit()
    p_value = breaks_cusumolsresid(model.resid)[1]
    return -np.log(max(p_value, 1e-10)) if np.isfinite(p_value) else np.nan

def _near_boundary_contrasts(A: np.ndarray, B: np.ndarray, rff_cfg: RFFConfig,
                             ks: tuple[int,...] = None) -> np.ndarray:
    if ks is None:
        ks = (64,)

    feats = []; nA, nB = len(A), len(B)
    for k in ks:
        k_eff = int(min(k, nA, nB))
        if k_eff <= 1:
            feats.extend([np.nan] * 8); continue
        At, Bt = A[-k_eff:], B[:k_eff]
        feats.extend([_wasserstein(At, Bt), _ks(At, Bt), _mmd2_rff(At, Bt, rff_cfg), *_quantile_diffs(At, Bt)])
    return np.asarray(feats, dtype=float)

def _get_feature_names() -> list[str]:
    ROLL_SUMMARY = ["mean","std","slope","max","min","last_minus_first"]
    FEATURE_NAMES = [
        # Global contrasts
        "wasserstein", "ks", "mmd2_rff",
        "qdiff_p10", "qdiff_p25", "qdiff_p50", "qdiff_p75", "qdiff_p90",
        "acf1_diff_abs", "arp10_lr_stat", "ret_std_diff_abs", "absret_acf1_diff_abs",
        # A components
        "stat_trend_A", "stat_block_A", "stat_var_A", "stat_spec_A", "stat_dep_A",
        "stat_adf_A", "stat_kpss_A", "stat_pp_A",
        # B components
        "stat_trend_B", "stat_block_B", "stat_var_B", "stat_spec_B", "stat_dep_B",
        "stat_adf_B", "stat_kpss_B", "stat_pp_B",
        # Lengths basic
        "len_A", "len_B", "len_min",
        # Near-boundary (trimmed to 64 only)
        "nb64_w", "nb64_ks", "nb64_mmd", "nb64_q10", "nb64_q25", "nb64_q50", "nb64_q75", "nb64_q90",
        # Tests & moments across full (A+B)
        "chow_test", "cusum_test", "skew_diff_abs", "kurt_diff_abs",
        "entropy_diff", "var_diff", "slope_diff_abs",
        # Time/position/length extras
        "len2_min", "len2_max", "len_ratio", "log_len_A", "log_len_B", "sqrt_len_A", "sqrt_len_B", "n_eff_A", "n_eff_B",
        "pos_max_A","pos_min_A","pos_bigjump_A","pos_cusumpeak_A","pos_medcross_A","rate_signchg_A",
        "pos_max_B","pos_min_B","pos_bigjump_B","pos_cusumpeak_B","pos_medcross_B","rate_signchg_B",
        "slope_A_lin","curv_A_quad","slope_B_lin","curv_B_quad",
        "rollvar_slope_A","rollvar_slope_B","ewm_mean_diff_A","ewm_mean_diff_B",
        "run_longest_A","run_fracpos_A","run_longest_B","run_fracpos_B",
        "spec_centroid_A","spec_centroid_B",
        # Rolling summaries A (trimmed set)
        *[f"roll_mean_A_{k}"    for k in ROLL_SUMMARY],
        *[f"roll_var_A_{k}"     for k in ROLL_SUMMARY],
        *[f"roll_logvar_A_{k}"  for k in ROLL_SUMMARY],
        *[f"roll_acf1_A_{k}"    for k in ROLL_SUMMARY],
        *[f"roll_qspread_A_{k}" for k in ROLL_SUMMARY],
        "roll_kpss_rate_A",
        # Rolling summaries B (trimmed set)
        *[f"roll_mean_B_{k}"    for k in ROLL_SUMMARY],
        *[f"roll_var_B_{k}"     for k in ROLL_SUMMARY],
        *[f"roll_logvar_B_{k}"  for k in ROLL_SUMMARY],
        *[f"roll_acf1_B_{k}"    for k in ROLL_SUMMARY],
        *[f"roll_qspread_B_{k}" for k in ROLL_SUMMARY],
        "roll_kpss_rate_B",
        # Frequency-domain A
        "A_band_lo","A_band_lomid","A_band_midhi","A_band_hi",
        "A_band_lo_hi_ratio","A_band_lo_mid_ratio",
        "A_rolloff85","A_rolloff95",
        "A_centroid","A_spread","A_spec_skew","A_spec_kurt",
        "A_alpha_1overf",
        "A_peak_freq","A_peak_height_rel","A_peak_width_bins","A_peak_count",
        "A_spec_entropy","A_spec_flatness_psd",
        # Frequency-domain B
        "B_band_lo","B_band_lomid","B_band_midhi","B_band_hi",
        "B_band_lo_hi_ratio","B_band_lo_mid_ratio",
        "B_rolloff85","B_rolloff95",
        "B_centroid","B_spread","B_spec_skew","B_spec_kurt",
        "B_alpha_1overf",
        "B_peak_freq","B_peak_height_rel","A_peak_width_bins","B_peak_count",
        "B_spec_entropy","B_spec_flatness_psd",
        # Spectral compare
        "spec_L1_AB","spec_cos_AB","spec_KLsym_AB",
        # Change-point block
        "cp_mmd_stat","cp_mmd_pos","cp_mosum_stat","cp_mosum_pos",
        "cp_cusum_stat","cp_cusum_pos","cp_energy_stat","cp_energy_pos",
        "cp_bs_count","cp_bs_top1_pos","cp_bs_top1_stat",
        "cp_near_boundary_frac","cp_min_dist_boundary","cp_median_dist_boundary","cp_count_valid",
        # Robust/IQR A
        "A_iqr","A_idr","A_mad","A_mad_sigma","A_bowley_skew","A_moors_kurt",
        "A_trimmed_std80","A_winsor_std90","A_tukey15_frac","A_tukey30_frac","A_p95_over_p50","A_p50_over_p05",
        "A_ret_iqr","A_ret_mad","A_ret_bowley_skew","A_ret_abs_med",
        # Robust/IQR B
        "B_iqr","B_idr","B_mad","B_mad_sigma","B_bowley_skew","B_moors_kurt",
        "B_trimmed_std80","B_winsor_std90","B_tukey15_frac","B_tukey30_frac","B_p95_over_p50","B_p50_over_p05",
        "B_ret_iqr","B_ret_mad","B_ret_bowley_skew","B_ret_abs_med",
        # Robust diffs
        "rob_iqr_diff_abs","rob_idr_diff_abs","rob_mad_diff_abs",
        "rob_bowley_diff_abs","rob_moors_diff_abs"
    ]
    return FEATURE_NAMES

def _extract_AB(df_one: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    vals = df_one["value"].to_numpy(dtype=float)
    per = df_one["period"].to_numpy(dtype=int)
    return vals[per == 0], vals[per == 1]

def _stationarity_score_raw(segment: np.ndarray, enable_tests: bool = False) -> tuple[float, dict[str, float]]:
    x = np.asarray(segment, float).ravel(); n = x.size
    default = {k: 0.5 for k in ["trend","block","var","spec","dep","adf","kpss","pp"]}
    if n < 6: return 0.5, default
    t = np.arange(n)
    try: slope, _, *_ = stats.theilslopes(x, t)
    except Exception: slope = 0.0
    drift = abs(slope) * max(1, n - 1); s_trend = float(np.exp(-1.5 * drift))
    k = 2 if n < 18 else 3
    edges = np.linspace(0, n, k + 1, dtype=int)
    blocks = [x[edges[i]:edges[i + 1]] for i in range(k)]
    dists = [_energy_distance_norm(blocks[i], blocks[i + 1]) for i in range(k - 1)]
    s_block = float(np.exp(-2.0 * float(np.nanmedian(dists)))) if len(dists) and np.isfinite(np.nanmedian(dists)) else 0.5
    s_var = 0.7
    if k >= 2 and all(len(b) >= 2 for b in blocks):
        try:
            bf_stat, _ = stats.levene(*blocks, center='median'); s_var = 1.0 / (1.0 + 0.5 * float(bf_stat))
        except Exception: pass
    sf = _spectral_flatness_raw(x); s_spec = float(sf) if np.isfinite(sf) else 0.7
    acfs = []
    for lag in range(1, 4):
        if len(x) > lag: acfs.append(_acf_lag1(x[lag - 1:]))
    dep = float(np.nansum(np.abs(acfs))) if len(acfs) else np.nan
    s_dep = float(np.exp(-1.0 * dep)) if np.isfinite(dep) else 0.7
    tests = _stationarity_tests(x, enabled=enable_tests)
    s_adf, s_kpss, s_pp = float(tests['adf_score']), float(tests['kpss_score']), float(tests['pp_score'])
    components = {"trend": s_trend, "block": s_block, "var": s_var, "spec": s_spec, "dep": s_dep,
                  "adf": s_adf, "kpss": s_kpss, "pp": s_pp}
    vals = list(components.values())
    composite = float(np.clip(np.prod(vals) ** (1.0 / len(vals)), 0.0, 1.0))
    return composite, components

def _spectral_feature_block(x: np.ndarray) -> dict[str, float]:
    f, P = _psd_welch(x)
    if f.size == 0:
        return {k: np.nan for k in (
            ["band_lo","band_lomid","band_midhi","band_hi",
             "band_lo_hi_ratio","band_lo_mid_ratio",
             "rolloff85","rolloff95",
             "centroid","spread","spec_skew","spec_kurt",
             "alpha_1overf",
             "peak_freq","peak_height_rel","peak_width_bins","peak_count",
             "spec_entropy","spec_flatness"]
        )}
    pA = _spec_norm(P)
    _, bf = _band_powers(f, P)
    if bf.size != 4: bf = np.array([np.nan]*4, float)
    lo, lomid, midhi, hi = bf.tolist()
    lo_hi_ratio = lo / hi if np.isfinite(lo) and np.isfinite(hi) and hi > 0 else np.nan
    lo_mid_ratio = lo / (lomid + 1e-18) if np.isfinite(lo) and np.isfinite(lomid) and lomid > 0 else np.nan
    r85 = _spec_rolloff(f, pA, 0.85); r95 = _spec_rolloff(f, pA, 0.95)
    cen, spr, sk, ku = _spec_moments(f, pA)
    a = _spec_slope(f, P)
    pk_f, pk_h, pk_w, pk_n = _spec_peaks(f, P)
    H = _spec_entropy(pA)
    gm = float(np.exp(np.nanmean(_safe_log(P)))) if np.isfinite(P).all() and np.all(P > 0) else np.nan
    am = float(np.nanmean(P)) if np.isfinite(P).any() else np.nan
    sf = (gm / am) if (np.isfinite(gm) and np.isfinite(am) and am > 0) else np.nan
    return {
        "band_lo": lo, "band_lomid": lomid, "band_midhi": midhi, "band_hi": hi,
        "band_lo_hi_ratio": lo_hi_ratio, "band_lo_mid_ratio": lo_mid_ratio,
        "rolloff85": r85, "rolloff95": r95,
        "centroid": cen, "spread": spr, "spec_skew": sk, "spec_kurt": ku,
        "alpha_1overf": a,
        "peak_freq": pk_f, "peak_height_rel": pk_h, "peak_width_bins": pk_w, "peak_count": pk_n,
        "spec_entropy": H, "spec_flatness": sf
    }

def _spectral_compare_block(A: np.ndarray, B: np.ndarray) -> dict[str, float]:
    fA, PA = _psd_welch(A); fB, PB = _psd_welch(B)
    l1, cos, kl = _spec_compare_AB(fA, PA, fB, PB)
    return {"spec_L1_AB": l1, "spec_cos_AB": cos, "spec_KLsym_AB": kl}

def _cp_scan_mmd(Z: np.ndarray, rff_cfg, min_seg: int = 10) -> tuple[float, int]:
    n = len(Z); ks = _scan_splits_range(n, min_seg)
    if ks.size == 0: return (np.nan, -1)
    best_s, best_k = -np.inf, -1
    for k in ks:
        s = _mmd2_rff(Z[:k], Z[k:], rff_cfg)
        if np.isfinite(s) and s > best_s: best_s, best_k = s, k
    return (float(best_s) if np.isfinite(best_s) else np.nan, best_k)

def _cp_scan_mosum(Z: np.ndarray, h: int = 20) -> tuple[float, int]:
    Z = np.asarray(Z, float).ravel(); n = len(Z)
    if n < 3: return (np.nan, -1)
    h = int(max(3, min(h, n // 3)))
    if n < 2*h + 1: return (np.nan, -1)
    c = np.cumsum(np.insert(Z, 0, 0.0))
    def mean_range(i, j):
        m = j - i
        return (c[j] - c[i]) / m if m > 0 else np.nan
    stats_arr = []
    ks = np.arange(h, n - h, dtype=int)
    for k in ks:
        L = Z[k-h:k]; R = Z[k:k+h]
        muL = mean_range(k-h, k); muR = mean_range(k, k+h)
        sL = np.nanstd(L, ddof=1) if L.size > 1 else np.nan
        sR = np.nanstd(R, ddof=1) if R.size > 1 else np.nan
        scale = np.nanmean([sL, sR])
        val = abs(muL - muR) / (scale + 1e-12)
        stats_arr.append(val)
    stats_arr = np.asarray(stats_arr, float)
    if stats_arr.size == 0 or not np.isfinite(stats_arr).any(): return (np.nan, -1)
    j = int(np.nanargmax(stats_arr))
    return (float(stats_arr[j]), int(ks[j]))

def _cp_scan_cusum(Z: np.ndarray, min_seg: int = 10) -> tuple[float, int]:
    Z = np.asarray(Z, float).ravel(); n = len(Z)
    if n < 3: return (np.nan, -1)
    x = Z - np.nanmean(Z); c = np.nancumsum(x)
    lo, hi = min_seg, n - min_seg
    if hi <= lo: return (np.nan, -1)
    mid = c[lo:hi]; j = int(np.nanargmax(np.abs(mid)))
    k = lo + j; s = float(np.nanmax(np.abs(mid)))
    return (s if np.isfinite(s) else np.nan, k)

def _binary_segmentation(Z: np.ndarray, stat_fn, max_splits: int = 1, min_seg: int = 20) -> tuple[list[int], list[float]]:
    Z = np.asarray(Z, float).ravel(); n = len(Z)
    cps, scs = [], []
    def recurse(lo, hi, depth):
        if depth >= max_splits: return
        seg = Z[lo:hi]
        if seg.size < 2*min_seg: return
        s, k_local = stat_fn(seg)
        if (not np.isfinite(s)) or (k_local < 0): return
        k = lo + k_local; cps.append(k); scs.append(float(s))
    recurse(0, n, 0)
    return cps, scs

def _cp_consensus_features(nA: int, nB: int, candidates: dict[str, tuple[float, int]]) -> dict[str, float]:
    N = nA + nB
    if N <= 1:
        return {"cp_near_boundary_frac": np.nan, "cp_min_dist_boundary": np.nan,
                "cp_median_dist_boundary": np.nan, "cp_count_valid": 0.0}
    b = _cp_boundary_index(nA, nB); tol = max(2, int(0.05 * N))
    dists = []; near = 0; valid = 0
    for _, (s, k) in candidates.items():
        if (k is None) or (k < 0) or (not np.isfinite(s)): continue
        valid += 1; d = abs(k - b); dists.append(d / N)
        if d <= tol: near += 1
    if valid == 0:
        return {"cp_near_boundary_frac": np.nan, "cp_min_dist_boundary": np.nan,
                "cp_median_dist_boundary": np.nan, "cp_count_valid": 0.0}
    return {"cp_near_boundary_frac": float(near / valid),
            "cp_min_dist_boundary": float(np.nanmin(dists)),
            "cp_median_dist_boundary": float(np.nanmedian(dists)),
            "cp_count_valid": float(valid)}

def _quantiles(x: np.ndarray, ps: list[float]) -> np.ndarray:
    x = np.asarray(x, float)
    if x.size == 0: return np.array([np.nan]*len(ps), float)
    return np.nanpercentile(x, [p*100 for p in ps])

def _iqr(x: np.ndarray) -> float:
    q1, q3 = _quantiles(x, [0.25, 0.75])
    return float(q3 - q1) if np.isfinite(q1) and np.isfinite(q3) else np.nan

def _idr(x: np.ndarray) -> float:
    p10, p90 = _quantiles(x, [0.10, 0.90])
    return float(p90 - p10) if np.isfinite(p10) and np.isfinite(p90) else np.nan

def _mad(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    if x.size == 0: return np.nan
    med = np.nanmedian(x)
    return float(np.nanmedian(np.abs(x - med)))

def _bowley_skew(x: np.ndarray) -> float:
    q1, q2, q3 = _quantiles(x, [0.25, 0.5, 0.75])
    denom = (q3 - q1)
    if not (np.isfinite(q1) and np.isfinite(q2) and np.isfinite(q3)) or denom <= 0: return np.nan
    return float((q3 + q1 - 2*q2) / denom)

def _moors_kurtosis(x: np.ndarray) -> float:
    qs = _quantiles(x, [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875])
    if not np.isfinite(qs).all(): return np.nan
    Q1, Q2, Q3, Q4, Q5, Q6, Q7 = qs; denom = (Q6 - Q2)
    if denom <= 0: return np.nan
    return float(((Q7 - Q5) + (Q3 - Q1)) / denom)

def _trimmed_std(x: np.ndarray, trim: float = 0.1) -> float:
    lo, hi = _quantiles(x, [trim, 1 - trim])
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo >= hi: return np.nan
    xx = np.asarray(x, float); vals = xx[(xx >= lo) & (xx <= hi)]
    if vals.size < 2: return np.nan
    return float(np.nanstd(vals, ddof=1))

def _winsorized_std(x: np.ndarray, p: float = 0.05) -> float:
    lo, hi = _quantiles(x, [p, 1 - p])
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo > hi: return np.nan
    xx = np.clip(np.asarray(x, float), lo, hi)
    if xx.size < 2: return np.nan
    return float(np.nanstd(xx, ddof=1))

def _tukey_outlier_frac(x: np.ndarray, k: float = 1.5) -> float:
    q1, q3 = _quantiles(x, [0.25, 0.75])
    if not (np.isfinite(q1) and np.isfinite(q3)): return np.nan
    iqr = q3 - q1; lo = q1 - k * iqr; hi = q3 + k * iqr
    xx = np.asarray(x, float)
    if xx.size == 0: return np.nan
    return float(np.mean((xx < lo) | (xx > hi)))

def _robust_ratio(x: np.ndarray, p_num: float, p_den: float, eps: float = 1e-12) -> float:
    num, den = _quantiles(x, [p_num, p_den])
    if not (np.isfinite(num) and np.isfinite(den)) or abs(den) < eps: return np.nan
    return float(num / den)

def _robust_block(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, float).ravel()
    d = {
        "iqr": _iqr(x),
        "idr": _idr(x),
        "mad": _mad(x),
        "mad_sigma": (1.4826 * _mad(x)) if np.isfinite(_mad(x)) else np.nan,
        "bowley_skew": _bowley_skew(x),
        "moors_kurt": _moors_kurtosis(x),
        "trimmed_std80": _trimmed_std(x, 0.10),
        "winsor_std90": _winsorized_std(x, 0.05),
        "tukey15_frac": _tukey_outlier_frac(x, 1.5),
        "tukey30_frac": _tukey_outlier_frac(x, 3.0),
        "p95_over_p50": _robust_ratio(x, 0.95, 0.50),
        "p50_over_p05": _robust_ratio(x, 0.50, 0.05),
    }
    if x.size >= 2 and np.isfinite(x).sum() >= 2:
        r = np.diff(x)
        d.update({
            "ret_iqr": _iqr(r),
            "ret_mad": _mad(r),
            "ret_bowley_skew": _bowley_skew(r),
            "ret_abs_med": float(np.nanmedian(np.abs(r))) if r.size > 0 else np.nan,
        })
    else:
        d.update({"ret_iqr": np.nan, "ret_mad": np.nan, "ret_bowley_skew": np.nan, "ret_abs_med": np.nan})
    return d

# Core FE (gated PSD/CP/tests)

def _compute_features_one(
    df_one: pd.DataFrame,
    rff_cfg: RFFConfig,
    *,
    enable_psd: bool = False,
    enable_change_point: bool = False,
    enable_rolling_tests: bool = False,
    enable_stationarity_tests: bool = False
) -> tuple[np.ndarray, float, float]:
    A_raw, B_raw = _extract_AB(df_one)
    nA, nB = len(A_raw), len(B_raw)

    sA, sA_comp = _stationarity_score_raw(A_raw, enable_tests=enable_stationarity_tests)
    sB, sB_comp = _stationarity_score_raw(B_raw, enable_tests=enable_stationarity_tests)

    def _ts_slope(x):
        if len(x) < 3: return np.nan
        try: return float(stats.theilslopes(x, np.arange(len(x)))[0])
        except Exception: return np.nan
    slope_A, slope_B = _ts_slope(A_raw), _ts_slope(B_raw)
    f_slope_diff = float(abs(slope_B - slope_A)) if np.isfinite(slope_A) and np.isfinite(slope_B) else np.nan

    A, B = A_raw, B_raw
    f_w = _wasserstein(A, B) if min(nA, nB) >= 1 else np.nan
    f_ks = _ks(A, B) if min(nA, nB) >= 2 else np.nan
    f_mmd = _mmd2_rff(A, B, rff_cfg) if min(nA, nB) >= 2 else np.nan
    qdiff = _quantile_diffs(A, B) if min(nA, nB) >= 2 else np.array([np.nan]*5, float)

    acf1A, acf1B = _acf_lag1(A), _acf_lag1(B)
    f_acf1_diff = float(abs(acf1B - acf1A)) if np.isfinite(acf1A) and np.isfinite(acf1B) else np.nan

    if min(nA, nB) >= 30:
        f_ar = _arp_lr_stat(A, B, p=10)
        rA, rB = np.diff(A), np.diff(B)
        f_ret_std = float(abs(np.nanstd(rB) - np.nanstd(rA))) if len(rA) > 0 and len(rB) > 0 else np.nan
        absacfA = _acf_lag1(np.abs(rA)) if len(rA) > 1 else np.nan
        absacfB = _acf_lag1(np.abs(rB)) if len(rB) > 1 else np.nan
        f_absret_acf1 = float(abs(absacfB - absacfA)) if np.isfinite(absacfA) and np.isfinite(absacfB) else np.nan
    else:
        f_ar, f_ret_std, f_absret_acf1 = np.nan, np.nan, np.nan

    nb_feats = _near_boundary_contrasts(A, B, rff_cfg)

    f_chow = _chow_mean_test(A, B) if min(nA, nB) >= 2 else np.nan
    full_raw = np.concatenate([A_raw, B_raw]) if nA + nB > 0 else np.array([], float)
    f_cusum = _cusum_test(full_raw) if full_raw.size >= 3 else np.nan
    f_skew_diff = abs(stats.skew(B) - stats.skew(A)) if min(nA, nB) > 3 else np.nan
    f_kurt_diff = abs(stats.kurtosis(B) - stats.kurtosis(A)) if min(nA, nB) > 4 else np.nan

    if min(nA, nB) > 10:
        pooled = np.concatenate([A, B])
        bins = np.histogram_bin_edges(pooled, bins=20)
        histA, _ = np.histogram(A, bins=bins, density=True)
        histB, _ = np.histogram(B, bins=bins, density=True)
        f_entropy_diff = entropy(histB + 1e-12) - entropy(histA + 1e-12)
    else:
        f_entropy_diff = np.nan
    f_var_diff = abs(np.nanvar(B) - np.nanvar(A)) if min(nA, nB) > 2 else np.nan

    len_feats = _length_feats(nA, nB, acf1A, acf1B)
    posA = _position_feats(A_raw); posB = _position_feats(B_raw)
    slope_lin_A, curv_A = _trend_curvature_feats(A_raw)
    slope_lin_B, curv_B = _trend_curvature_feats(B_raw)
    rvsA = _rolling_var_slope(A_raw); rvsB = _rolling_var_slope(B_raw)
    ewmA = _ewm_contrast(A_raw); ewmB = _ewm_contrast(B_raw)
    runA = _run_feats(A_raw); runB = _run_feats(B_raw)
    scA = _spectral_centroid(A_raw); scB = _spectral_centroid(B_raw)

    rbA = _rolling_feature_block(A_raw, do_tests=enable_rolling_tests)
    rbB = _rolling_feature_block(B_raw, do_tests=enable_rolling_tests)

    def _flatten_rb(rb: dict[str, list[float]]) -> list[float]:
        vals = []
        for key in ["roll_mean","roll_var","roll_logvar","roll_acf1","roll_qspread"]:
            vals.extend(rb[key])
        vals.extend(rb["rate_kpss_sig"])
        return vals

    rollA_vec = _flatten_rb(rbA); rollB_vec = _flatten_rb(rbB)

    spec_vec = np.full(41, np.nan, dtype=float)
    if enable_psd:
        sfA = _spectral_feature_block(A_raw)
        sfB = _spectral_feature_block(B_raw)
        scAB = _spectral_compare_block(A_raw, B_raw)
        spec_vec = np.array([
            sfA["band_lo"], sfA["band_lomid"], sfA["band_midhi"], sfA["band_hi"],
            sfA["band_lo_hi_ratio"], sfA["band_lo_mid_ratio"],
            sfA["rolloff85"], sfA["rolloff95"],
            sfA["centroid"], sfA["spread"], sfA["spec_skew"], sfA["spec_kurt"],
            sfA["alpha_1overf"],
            sfA["peak_freq"], sfA["peak_height_rel"], sfA["peak_width_bins"], sfA["peak_count"],
            sfA["spec_entropy"], sfA["spec_flatness"],
            sfB["band_lo"], sfB["band_lomid"], sfB["band_midhi"], sfB["band_hi"],
            sfB["band_lo_hi_ratio"], sfB["band_lo_mid_ratio"],
            sfB["rolloff85"], sfB["rolloff95"],
            sfB["centroid"], sfB["spread"], sfB["spec_skew"], sfB["spec_kurt"],
            sfB["alpha_1overf"],
            sfB["peak_freq"], sfB["peak_height_rel"], sfB["peak_width_bins"], sfB["peak_count"],
            sfB["spec_entropy"], sfB["spec_flatness"],
            scAB["spec_L1_AB"], scAB["spec_cos_AB"], scAB["spec_KLsym_AB"],
        ], dtype=float)

    cp_vec = np.full(15, np.nan, dtype=float)
    if enable_change_point:
        Z = np.concatenate([A_raw, B_raw])
        cp_mmd_s, cp_mmd_k = _cp_scan_mmd(Z, rff_cfg)
        cp_mosum_s, cp_mosum_k = _cp_scan_mosum(Z)
        cp_cusum_s, cp_cusum_k = _cp_scan_cusum(Z)
        cp_energy_s, cp_energy_k = (np.nan, -1) # Placeholder
        bs_cps, bs_scs = _binary_segmentation(Z, _cp_scan_cusum)

        candidates = {
            "mmd": (cp_mmd_s, cp_mmd_k), "mosum": (cp_mosum_s, cp_mosum_k),
            "cusum": (cp_cusum_s, cp_cusum_k), "energy": (cp_energy_s, cp_energy_k)
        }
        cp_cons = _cp_consensus_features(nA, nB, candidates)

        cp_vec = np.array([
            cp_mmd_s, cp_mmd_k / (nA+nB) if (nA+nB)>0 else -1,
            cp_mosum_s, cp_mosum_k / (nA+nB) if (nA+nB)>0 else -1,
            cp_cusum_s, cp_cusum_k / (nA+nB) if (nA+nB)>0 else -1,
            cp_energy_s, cp_energy_k / (nA+nB) if (nA+nB)>0 else -1,
            len(bs_cps), bs_cps[0]/(nA+nB) if len(bs_cps)>0 and (nA+nB)>0 else -1,
            bs_scs[0] if len(bs_scs)>0 else -1,
            cp_cons["cp_near_boundary_frac"], cp_cons["cp_min_dist_boundary"],
            cp_cons["cp_median_dist_boundary"], cp_cons["cp_count_valid"],
        ])

    rA = _robust_block(A_raw); rB = _robust_block(B_raw)
    robust_vec = np.array([
        rA["iqr"], rA["idr"], rA["mad"], rA["mad_sigma"], rA["bowley_skew"], rA["moors_kurt"],
        rA["trimmed_std80"], rA["winsor_std90"], rA["tukey15_frac"], rA["tukey30_frac"], rA["p95_over_p50"], rA["p50_over_p05"],
        rA["ret_iqr"], rA["ret_mad"], rA["ret_bowley_skew"], rA["ret_abs_med"],
        rB["iqr"], rB["idr"], rB["mad"], rB["mad_sigma"], rB["bowley_skew"], rB["moors_kurt"],
        rB["trimmed_std80"], rB["winsor_std90"], rB["tukey15_frac"], rB["tukey30_frac"], rB["p95_over_p50"], rB["p50_over_p05"],
        rB["ret_iqr"], rB["ret_mad"], rB["ret_bowley_skew"], rB["ret_abs_med"],
        (abs(rB["iqr"] - rA["iqr"]) if np.isfinite(rA["iqr"]) and np.isfinite(rB["iqr"]) else np.nan),
        (abs(rB["idr"] - rA["idr"]) if np.isfinite(rA["idr"]) and np.isfinite(rB["idr"]) else np.nan),
        (abs(rB["mad"] - rA["mad"]) if np.isfinite(rA["mad"]) and np.isfinite(rB["mad"]) else np.nan),
        (abs(rB["bowley_skew"] - rA["bowley_skew"]) if np.isfinite(rA["bowley_skew"]) and np.isfinite(rB["bowley_skew"]) else np.nan),
        (abs(rB["moors_kurt"] - rA["moors_kurt"]) if np.isfinite(rA["moors_kurt"]) and np.isfinite(rB["moors_kurt"]) else np.nan),
    ], dtype=float)

    feats = np.concatenate([
        np.array([
            f_w, f_ks, f_mmd, *qdiff.tolist(),
            f_acf1_diff, f_ar, f_ret_std, f_absret_acf1,
            sA_comp["trend"], sA_comp["block"], sA_comp["var"], sA_comp["spec"], sA_comp["dep"],
            sA_comp["adf"], sA_comp["kpss"], sA_comp["pp"],
            sB_comp["trend"], sB_comp["block"], sB_comp["var"], sB_comp["spec"], sB_comp["dep"],
            sB_comp["adf"], sB_comp["kpss"], sB_comp["pp"],
            float(nA), float(nB), float(min(nA, nB))
        ]),
        nb_feats,
        np.array([
            f_chow, f_cusum, f_skew_diff, f_kurt_diff,
            f_entropy_diff, f_var_diff, f_slope_diff
        ]),
        np.array(len_feats),
        np.array(posA), np.array(posB),
        np.array([slope_lin_A, curv_A, slope_lin_B, curv_B]),
        np.array([rvsA, rvsB, ewmA, ewmB]),
        np.array(runA), np.array(runB),
        np.array([scA, scB]),
        np.array(rollA_vec), np.array(rollB_vec),
        spec_vec,
        cp_vec,
        robust_vec
    ]).astype(float)

    return _safe_num(feats), float(sA), float(sB)

#  Model adapter 

# ====================
# GBDTAdapter CLASS
# ====================

class GBDTAdapter:
    def __init__(self, model: str = "lgbm", random_state: int = 7):
        self.model_name = model
        self.random_state = random_state
        self.est = None

        self._has_lgb = False
        try:
            import lightgbm
            self._has_lgb = True
        except ImportError:
            pass

        self._has_cat = False
        try:
            import catboost
            self._has_cat = True
        except ImportError:
            pass

    def build(self, params: dict):
        if self.model_name == "lgbm" and self._has_lgb:
            import lightgbm as lgb
            p = {
                "objective": "binary", "n_estimators": params.get("n_estimators", 500),
                "learning_rate": params.get("learning_rate", 0.03), "subsample": params.get("subsample", 0.8),
                "colsample_bytree": params.get("colsample_bytree", 0.8), "reg_lambda": params.get("reg_lambda", 1.0),
                "reg_alpha": params.get("reg_alpha", 0.0), "min_child_samples": params.get("min_child_weight", 3),
                "num_leaves": params.get("num_leaves", 31), "max_depth": params.get("max_depth", -1),
                "random_state": self.random_state, "metric": "auc",
            }
            self.est = lgb.LGBMClassifier(**p)
        elif self.model_name == "cat" and self._has_cat:
            import catboost as cb
            p = {
                "loss_function": "Logloss", "iterations": params.get("n_estimators", 500),
                "learning_rate": params.get("learning_rate", 0.03), "subsample": params.get("subsample", 0.8),
                "l2_leaf_reg": params.get("reg_lambda", 1.0), "random_seed": self.random_state,
                "depth": params.get("max_depth", 6), "eval_metric": "AUC", "verbose": False
            }
            self.est = cb.CatBoostClassifier(**p)
        else:
            p = {
                'objective': 'binary:logistic', 'n_estimators': params.get("n_estimators", 500),
                'learning_rate': params.get("learning_rate", 0.03), 'subsample': params.get("subsample", 0.8),
                'colsample_bytree': params.get("colsample_bytree", 0.8), 'colsample_bylevel': params.get("colsample_bylevel", 0.8),
                'reg_lambda': params.get("reg_lambda", 1.0), 'reg_alpha': params.get("reg_alpha", 0.1),
                'min_child_weight': params.get("min_child_weight", 3), 'gamma': params.get("gamma", 0.1),
                'max_depth': params.get("max_depth", 4), 'random_state': self.random_state,
                'eval_metric': 'auc', 'missing': np.nan,
            }
            # CHANGE: Conditionally add early stopping rounds only if provided in params.
            if 'early_stopping_rounds' in params:
                p['early_stopping_rounds'] = params['early_stopping_rounds']

            self.est = xgb.XGBClassifier(**p)
        return self

    def fit(self, X, y, sample_weight=None, eval_set=None):
        if eval_set is not None:
            if self.model_name == 'lgbm' and self._has_lgb:
                import lightgbm as lgb
                self.est.fit(X, y, sample_weight=sample_weight, eval_set=eval_set, callbacks=[lgb.early_stopping(25, verbose=False)])
            elif self.model_name == 'cat' and self._has_cat:
                self.est.fit(X, y, sample_weight=sample_weight, eval_set=eval_set, early_stopping_rounds=25, verbose=False)
            else: # XGBoost
                self.est.fit(X, y, sample_weight=sample_weight, eval_set=eval_set, verbose=False)
        else:
            self.est.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.est.predict_proba(X)

    @property
    def feature_importances_(self):
        try:
            return self.est.feature_importances_
        except Exception:
            try:
                d = self.est.get_booster().get_score(importance_type='gain')
                return d
            except Exception:
                return None

# ===============
# GBDTAdapter CLASS
# ===============

# Orchestration & New Helpers 

def _cost_to_flags(allow_cost: set[str]) -> dict:
    enable_psd = "expensive" in allow_cost
    enable_change_point = "expensive" in allow_cost
    enable_rolling_tests = "expensive" in allow_cost
    enable_stationarity_tests = "moderate" in allow_cost
    return dict(
        enable_psd=enable_psd,
        enable_change_point=enable_change_point,
        enable_rolling_tests=enable_rolling_tests,
        enable_stationarity_tests=enable_stationarity_tests
    )

def _align_target(y_train: pd.Series, gids: np.ndarray) -> np.ndarray:
    return y_train.loc[gids].values

def _create_feature_matrix(X_df: pd.DataFrame, y_df: pd.Series, rff_cfg: RFFConfig, flags: dict, n_jobs: int = -1):
    """Separates feature generation and initial pruning from the main train logic."""
    print("Step 1: Extracting all features...")
    gids = X_df.index.get_level_values('id').unique()
    df_groups = [X_df.loc[gid] for gid in gids]

    results = Parallel(n_jobs=n_jobs, verbose=0, backend='threading')(
        delayed(_compute_features_one)(df, rff_cfg, **flags) for df in df_groups
    )

    feats_list, _, _ = zip(*results)
    X_full = np.vstack(feats_list)
    y = _align_target(y_df, gids).astype(int)
    groups = gids
    feature_names = _get_feature_names()

    print(f"-> Extracted {X_full.shape[1]} raw features for {X_full.shape[0]} samples.")

    X_pruned, prune_mask = _prune_dead_features(X_full, nan_thresh=0.98)
    pruned_names = [name for name, keep in zip(feature_names, prune_mask) if keep]
    print(f"-> Pruned dead features. Kept {X_pruned.shape[1]} features.")

    return X_pruned, y, groups, pruned_names, prune_mask

def _get_l1_insights(X: np.ndarray, y: np.ndarray, feature_names: list[str]):
    """Trains a Logistic Regression with L1 to find influential features."""
    print("\nStep Extra: Generating L1 Regularization Insights...")
    scaler = StandardScaler()
    imputer = SimpleImputer(strategy='median')

    X_imputed = imputer.fit_transform(X)
    X_scaled = scaler.fit_transform(X_imputed)

    l1_model = LogisticRegression(
        penalty='l1', C=0.1, solver='liblinear', random_state=42, max_iter=200
    )
    l1_model.fit(X_scaled, y)

    coef_df = pd.DataFrame({
        'feature': feature_names,
        'coef': l1_model.coef_[0]
    })

    influential_features = coef_df[np.abs(coef_df['coef']) > 1e-5].copy()
    influential_features['coef_abs'] = influential_features['coef'].abs()
    influential_features = influential_features.sort_values('coef_abs', ascending=False).drop('coef_abs', axis=1)

    print("-> Top 15 most influential features according to L1 regularization:")
    print(influential_features.head(15).to_string(index=False))
    print("-" * 50)

def _quick_screen_topk(X: np.ndarray, y: np.ndarray, groups: np.ndarray, *, model_name: str = "lgbm", random_state: int = 42, top_k: int = 96) -> np.ndarray:
    uniq = np.unique(groups)
    grp_lab = np.array([y[groups == g][0] for g in uniq])
    tr_g, va_g = train_test_split(uniq, test_size=0.2, random_state=random_state, stratify=grp_lab)
    tr_m, va_m = np.isin(groups, tr_g), np.isin(groups, va_g)

    imputer = SimpleImputer(strategy='median')
    X_tr = imputer.fit_transform(X[tr_m])

    base = {"n_estimators": 100, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "max_depth": 4}
    clf = GBDTAdapter(model=model_name, random_state=random_state).build(base)
    clf.fit(X_tr, y[tr_m])

    imp = clf.feature_importances_
    if imp is None or not hasattr(imp, '__len__'): imp = np.zeros(X.shape[1])

    imp = np.nan_to_num(imp, nan=0.0)
    k = min(top_k, X.shape[1])
    keep_idx = np.argsort(imp)[-k:]
    mask = np.zeros(X.shape[1], dtype=bool)
    mask[keep_idx] = True
    return mask

def _select_features_rfe(X: np.ndarray, y: np.ndarray, n_features: int, random_state: int) -> np.ndarray:
    """Performs RFE to select a fixed number of features."""
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)

    estimator = LogisticRegression(solver='liblinear', random_state=random_state)

    selector = RFE(estimator, n_features_to_select=n_features, step=0.1, verbose=0)
    selector.fit(X_imputed, y)

    return selector.support_

def _select_features_permutation(X: np.ndarray, y: np.ndarray, groups: np.ndarray, model_name: str, n_features: int, random_state: int) -> np.ndarray:
    """Uses permutation importance on a hold-out set to select features."""
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)

    uniq = np.unique(groups)
    grp_lab = np.array([y[groups == g][0] for g in uniq])
    tr_g, va_g = train_test_split(uniq, test_size=0.25, random_state=random_state, stratify=grp_lab)
    tr_m, va_m = np.isin(groups, tr_g), np.isin(groups, va_g)

    X_tr, y_tr = X_imputed[tr_m], y[tr_m]
    X_va, y_va = X_imputed[va_m], y[va_m]

    model_params = {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 4}
    clf = GBDTAdapter(model=model_name, random_state=random_state).build(model_params)
    clf.fit(X_tr, y_tr)

    result = permutation_importance(clf.est, X_va, y_va, n_repeats=3, random_state=random_state, n_jobs=-1)

    importances = result.importances_mean
    keep_idx = np.argsort(importances)[-n_features:]
    mask = np.zeros_like(importances, dtype=bool)
    mask[keep_idx] = True
    return mask

def _apply_pca(X_train: np.ndarray, X_test: np.ndarray, n_components: typing.Union[int, float]):
    """Fits PCA on training data and transforms both train and test sets."""
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()

    X_train_imputed = imputer.fit_transform(X_train)
    X_train_scaled = scaler.fit_transform(X_train_imputed)

    pca = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)

    if X_test.shape[1] > 0:
        X_test_imputed = imputer.transform(X_test)
        X_test_scaled = scaler.transform(X_test_imputed)
        X_test_pca = pca.transform(X_test_scaled)
    else:
        X_test_pca = np.array([[]])

    print(f"-> PCA applied. Original dim: {X_train.shape[1]}, New dim: {X_train_pca.shape[1]}")

    return X_train_pca, X_test_pca, imputer, scaler, pca


# Leakage probes
def _synthetic_leak_feature(y: np.ndarray, groups: np.ndarray, random_state: int = 7) -> np.ndarray:
    """Creates a synthetic feature that leaks target information through group means."""
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=random_state)
    leak_feature = np.zeros_like(y, dtype=float)

    for tr_idx, va_idx in cv.split(np.zeros_like(y), y, groups):
        tr_groups, tr_y = groups[tr_idx], y[tr_idx]
        means = {g: np.mean(tr_y[tr_groups == g]) for g in np.unique(tr_groups)}
        leak_feature[va_idx] = np.array([means.get(g, np.nan) for g in groups[va_idx]])

    with np.errstate(all='ignore'):
        leak_feature = np.nan_to_num(leak_feature - np.nanmean(leak_feature), nan=0.0)
    return leak_feature.reshape(-1, 1)

def _leakage_guard(X: np.ndarray, y: np.ndarray, groups: np.ndarray, model_name: str, random_state: int = 7):
    """Checks for data leakage by testing if synthetic features improve AUC."""
    cv = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=random_state)

    base_aucs = []
    for tr_idx, va_idx in cv.split(X, y, groups):
        clf = GBDTAdapter(model=model_name, random_state=random_state).build({})
        clf.fit(X[tr_idx], y[tr_idx])
        base_aucs.append(roc_auc_score(y[va_idx], clf.predict_proba(X[va_idx])[:,1]))
    base_auc = float(np.mean(base_aucs))

    rng = np.random.default_rng(random_state)
    noise_feature = rng.normal(0, 1, size=(X.shape[0], 1))
    X_with_noise = np.hstack([X, noise_feature])

    noise_aucs = []
    for tr_idx, va_idx in cv.split(X_with_noise, y, groups):
        clf = GBDTAdapter(model=model_name, random_state=random_state).build({})
        clf.fit(X_with_noise[tr_idx], y[tr_idx])
        noise_aucs.append(roc_auc_score(y[va_idx], clf.predict_proba(X_with_noise[va_idx])[:,1]))
    noise_auc = float(np.mean(noise_aucs))

    if noise_auc - base_auc > 0.01:
        raise RuntimeError(f"Leakage guard failed: noise feature improved AUC by {noise_auc - base_auc:.3f}")

    leak_feature = _synthetic_leak_feature(y, groups, random_state)
    X_with_leak = np.hstack([X, leak_feature])

    leak_aucs = []
    for tr_idx, va_idx in cv.split(X_with_leak, y, groups):
        clf = GBDTAdapter(model=model_name, random_state=random_state).build({})
        clf.fit(X_with_leak[tr_idx], y[tr_idx])
        leak_aucs.append(roc_auc_score(y[va_idx], clf.predict_proba(X_with_leak[va_idx])[:,1]))
    leak_auc = float(np.mean(leak_aucs))

    if leak_auc - base_auc > 0.02:
        raise RuntimeError(f"Leakage guard failed: synthetic leak improved AUC by {leak_auc - base_auc:.3f}")

# TRAIN & INFER 

def train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_directory_path: str,
):
    os.makedirs(model_directory_path, exist_ok=True)

    #  This dictionary is the main control panel for the pipeline 
    TRAIN_CONFIG = {
        # Feature selection method: 'topk', 'rfe', 'permutation'
        "feature_selection_method": "rfe",
        "n_features_to_select": 64,  # Used by all selection methods

        # Dimensionality Reduction via PCA
        "use_pca": False,
        # Can be integer (e.g., 32) or float for variance explained (e.g., 0.95)
        "pca_components": 32,

        # General settings
        "allow_cost": {"cheap", "moderate"}, # "cheap", "moderate", "expensive"
        "model": "lgbm",
        "n_splits_cv": 5,
        "random_state": 42,
    }

    print("Starting training process with configuration:")
    for key, val in TRAIN_CONFIG.items():
        print(f"- {key}: {val}")
    print("-" * 50)

    rs = int(TRAIN_CONFIG["random_state"])
    model_name = TRAIN_CONFIG["model"]
    flags = _cost_to_flags(set(TRAIN_CONFIG["allow_cost"]))
    rff = _rff_setup(D=256, sigma=1.0, seed=rs)

    X_pruned, y, groups, pruned_names, prune_mask = _create_feature_matrix(
        X_train, y_train, rff, flags, n_jobs=-1
    )

    _get_l1_insights(X_pruned, y, pruned_names)

    print(f"\nStep 2: Performing {TRAIN_CONFIG['n_splits_cv']}-Fold Cross-Validation...")
    cv = StratifiedGroupKFold(n_splits=TRAIN_CONFIG['n_splits_cv'], shuffle=True, random_state=rs)
    oof_preds, oof_true = [], []

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X_pruned, y, groups)):
        X_tr, X_va = X_pruned[tr_idx], X_pruned[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        sel_method = TRAIN_CONFIG["feature_selection_method"]
        n_feats = TRAIN_CONFIG["n_features_to_select"]

        selection_mask_local = np.ones(X_tr.shape[1], dtype=bool)
        if sel_method == 'topk':
            selection_mask_local = _quick_screen_topk(X_tr, y_tr, groups[tr_idx], model_name=model_name, random_state=rs, top_k=n_feats)
        elif sel_method == 'rfe':
            selection_mask_local = _select_features_rfe(X_tr, y_tr, n_features=n_feats, random_state=rs)
        elif sel_method == 'permutation':
            selection_mask_local = _select_features_permutation(X_tr, y_tr, groups[tr_idx], model_name, n_features=n_feats, random_state=rs)

        X_tr_selected = X_tr[:, selection_mask_local]
        X_va_selected = X_va[:, selection_mask_local]

        if TRAIN_CONFIG["use_pca"]:
            X_tr_final, X_va_final, _, _, _ = _apply_pca(
                X_tr_selected, X_va_selected, TRAIN_CONFIG["pca_components"]
            )
        else:
            imputer = SimpleImputer(strategy='median')
            X_tr_final = imputer.fit_transform(X_tr_selected)
            X_va_final = imputer.transform(X_va_selected)

        model_params = {"n_estimators": 800, "learning_rate": 0.03, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.8}
        clf = GBDTAdapter(model=model_name, random_state=rs).build(model_params)
        clf.fit(X_tr_final, y_tr, eval_set=[(X_va_final, y_va)])

        preds = clf.predict_proba(X_va_final)[:, 1]
        oof_preds.extend(preds)
        oof_true.extend(y_va)
        fold_auc = roc_auc_score(y_va, preds)
        print(f"  Fold {fold+1}/{TRAIN_CONFIG['n_splits_cv']} AUC: {fold_auc:.5f}")

    cv_auc = roc_auc_score(oof_true, oof_preds)
    print(f"\n-> Overall Cross-Validation AUC: {cv_auc:.5f}")
    print("-" * 50)

    print("\nStep 3: Training final model on all data...")

    final_selection_mask = np.ones(X_pruned.shape[1], dtype=bool)
    if TRAIN_CONFIG["feature_selection_method"] == 'topk':
        final_selection_mask = _quick_screen_topk(X_pruned, y, groups, model_name=model_name, random_state=rs, top_k=TRAIN_CONFIG["n_features_to_select"])
    elif TRAIN_CONFIG["feature_selection_method"] == 'rfe':
        final_selection_mask = _select_features_rfe(X_pruned, y, n_features=TRAIN_CONFIG["n_features_to_select"], random_state=rs)
    elif TRAIN_CONFIG["feature_selection_method"] == 'permutation':
        final_selection_mask = _select_features_permutation(X_pruned, y, groups, model_name, n_features=TRAIN_CONFIG["n_features_to_select"], random_state=rs)

    X_selected = X_pruned[:, final_selection_mask]
    selected_names = [name for name, keep in zip(pruned_names, final_selection_mask) if keep]
    print(f"-> Final feature selection done. Kept {len(selected_names)} features.")

    final_imputer, final_scaler, final_pca = None, None, None
    if TRAIN_CONFIG["use_pca"]:
        _, _, final_imputer, final_scaler, final_pca = _apply_pca(
            X_selected, np.array([[]]), TRAIN_CONFIG["pca_components"]
        )
        X_final, _, _, _, _ = _apply_pca(X_selected, X_selected, TRAIN_CONFIG["pca_components"])
    else:
        final_imputer = SimpleImputer(strategy='median')
        X_final = final_imputer.fit_transform(X_selected)

    final_params = {"n_estimators": 1000, "learning_rate": 0.025, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.8}
    final_clf = GBDTAdapter(model=model_name, random_state=rs).build(final_params)
    final_clf.fit(X_final, y)

    print("\nStep 4: Saving model and artifacts...")

    artifacts = {
        "config": TRAIN_CONFIG,
        "flags": flags,
        "rff": {"omega": rff.omega, "b": rff.b, "sigma": rff.sigma},
        "prune_mask": prune_mask,
        "selection_mask": final_selection_mask,
        "selected_feature_names": selected_names,
        "imputer": final_imputer,
        "scaler": final_scaler,
        "pca_model": final_pca,
    }
    joblib.dump(final_clf, os.path.join(model_directory_path, "model.joblib"))
    joblib.dump(artifacts, os.path.join(model_directory_path, "artifacts.joblib"))
    print("-> Training complete and artifacts saved.")


def infer(
    X_test: typing.Iterable[pd.DataFrame],
    model_directory_path: str,
):
    clf: GBDTAdapter = joblib.load(os.path.join(model_directory_path, "model.joblib"))
    art = joblib.load(os.path.join(model_directory_path, "artifacts.joblib"))

    flags = art["flags"]
    rff_d = art["rff"]
    rff = RFFConfig(omega=np.asarray(rff_d["omega"]), b=np.asarray(rff_d["b"]), sigma=float(rff_d["sigma"]))

    prune_mask = art["prune_mask"]
    selection_mask = art["selection_mask"]

    imputer = art["imputer"]
    scaler = art["scaler"]
    pca_model = art["pca_model"]
    use_pca = art["config"].get("use_pca", False)

    yield

    for df_one in X_test:
        feats, _, _ = _compute_features_one(df_one, rff, **flags)

        x_pruned = feats.reshape(1, -1)[:, prune_mask]
        x_selected = x_pruned[:, selection_mask]

        if use_pca:
            x_imputed = imputer.transform(x_selected)
            x_scaled = scaler.transform(x_imputed)
            x_final = pca_model.transform(x_scaled)
        else:
            x_final = imputer.transform(x_selected)

        p = clf.predict_proba(x_final)[0, 1]
        yield float(np.clip(p, 0.0, 1.0))