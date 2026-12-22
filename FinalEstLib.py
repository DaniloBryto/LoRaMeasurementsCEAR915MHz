# =============================================================================
# FinalEstLib.py -- consolidated library, paper nomenclature
# =============================================================================
"""
Model names used throughout (and only these):

    FD          fixed distribution per regime, GB2 components, constant shapes
    PC          partially conditioned: only the scale varies, log-LINEAR in RSSI
                (this is the specification adopted in the revision)
    PC-Q        partially conditioned with a log-QUADRATIC scale link
                (the "PC" of the original submission; supplementary, rejected)
    FC          fully conditioned: a, b, p, q all log-linear in RSSI
    H-GB2       single-component GB2, all four parameters log-linear in RSSI
    C-Gamma     conditional gamma, shape and scale log-linear in RSSI
    C-Weibull   conditional Weibull, shape and scale log-linear in RSSI
    FD-Gamma    FD structure with gamma components      (Table 3)
    FD-Weibull  FD structure with Weibull components    (Table 3)
    FD-GG       FD structure with generalized-gamma components (Table 3)

Every reported NLL is the data NLL. Marginals are exact empirical means over
the RSSI sample. kappa may be fixed per specification (kappa_fixed), in which
case the parameter count drops by one.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize
from scipy.special import (betainc, digamma, expit, gammainc, gammaln,
                           logsumexp)

__version__ = "4.1.0"

_trapz = getattr(np, "trapezoid", None)
if _trapz is None:
    _trapz = lambda y, x, axis=-1: np.trapz(y, x, axis=axis)

EULER = 0.5772156649015329
PENALTY = 1e6
LOG10 = np.log(10.0)


# =============================================================================
# 0. helpers
# =============================================================================
def to_db(gamma):
    return 10.0 * np.log10(np.clip(np.asarray(gamma, float), 1e-300, None))


def from_db(snr_db):
    return 10.0 ** (0.1 * np.asarray(snr_db, float))


def rssi_to_rcenter(rssi):
    return float(np.mean(np.asarray(rssi, float)))


def _safe_log(x):
    x = np.asarray(x, float)
    return np.log(np.where(x > 0, x, 1.0))


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def source_hash(path=None):
    path = path or __file__
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:16]
    except Exception:
        return "n/a"


# =============================================================================
# 1. reader
# =============================================================================
def parse_lora_log(filepath, max_rows=None):
    import re
    with open(filepath, "r", encoding="utf-8", errors="ignore") as fh:
        lines = fh.readlines()
    date_str = None
    for line in lines:
        if "Log started" in line:
            m = re.search(r"Log started[:\s]+(\d{4}-\d{2}-\d{2})", line)
            if m:
                date_str = m.group(1)
            break
    data_lines = [ln.strip() for ln in lines
                  if re.match(r"^\d{2}:\d{2}:\d{2}", ln.strip())]
    if not data_lines:
        raise ValueError(f"No data rows found in {filepath}")
    if max_rows:
        data_lines = data_lines[:max_rows]
    rows = [ln.split()[:7] for ln in data_lines if len(ln.split()) >= 7]
    df = pd.DataFrame(rows, columns=["Timestamp", "Rec", "Lost", "RSSI",
                                     "SNR", "BE", "#B"])
    for col in ["Rec", "Lost", "RSSI", "SNR", "BE", "#B"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    base = date_str if date_str else "2026-01-01"
    df["Timestamp_full"] = pd.to_datetime(base + " " + df["Timestamp"],
                                          errors="coerce")
    return df


def rssi_corrector(df, verbose=False):
    df = df.copy()
    mask = df["SNR"] < 0
    df.loc[mask, "RSSI"] = (df.loc[mask, "RSSI"]
                            + 1.0 * df.loc[mask, "SNR"]).astype(int)
    if verbose and mask.any():
        print(f"  rssi_corrector: corrected {int(mask.sum())}/{len(df)} rows")
    return df


def combine_lora_measurements(base_folder, measurements, max_rows=None,
                              verbose=False):
    frames = []
    for floor, dist_dict in measurements.items():
        for dist, fname in dist_dict.items():
            path = fname if os.path.isabs(fname) else os.path.join(base_folder, fname)
            try:
                if path.lower().endswith(".xlsx"):
                    df = pd.read_excel(path, nrows=max_rows)
                else:
                    df = parse_lora_log(path, max_rows=max_rows)
            except Exception as exc:
                if verbose:
                    print(f"  skip {path}: {exc}")
                continue
            df = df.sort_values("Timestamp_full").reset_index(drop=True)
            df["loss_delta"] = df["Lost"].diff().fillna(0).astype(int)
            df["loss_event"] = (df["loss_delta"] > 0).astype(int)
            t0 = df["Timestamp_full"].iloc[0]
            df["time_sec"] = (df["Timestamp_full"] - t0).dt.total_seconds()
            df["floor"] = floor
            df["distance_m"] = dist
            frames.append(df)
            if verbose:
                print(f"  floor {floor} / {dist} m: {len(df)} rows")
    if not frames:
        raise ValueError("No data could be read.")
    return pd.concat(frames, ignore_index=True)


def prepare_data(df):
    rssi = df["RSSI"].to_numpy(float)
    snr_db = df["SNR"].to_numpy(float)
    return dict(rssi=rssi, snr_db=snr_db, snr=from_db(snr_db),
                N=len(rssi), r_center=rssi_to_rcenter(rssi), frame=df)


def make_synthetic(n=15000, seed=0, r_center=-85.376):
    rng = np.random.default_rng(seed)
    rssi = np.clip(rng.normal(r_center, 12.0, n), -113, -43)
    mu = np.where(rssi > -82.0, -6.0 + 0.11 * (rssi + 82.0),
                  -6.0 + 0.55 * (rssi + 82.0))
    sd = np.where(rssi > -82.0, 1.1, 2.2)
    snr_db = mu + rng.standard_t(df=6, size=n) * sd / np.sqrt(6 / 4)
    return pd.DataFrame(dict(RSSI=rssi, SNR=snr_db,
                             floor=rng.integers(0, 4, n),
                             distance_m=rng.choice([1, 5, 10, 20, 30, 40, 50, 60], n)))


# =============================================================================
# 2. densities
# =============================================================================
def gb2_lpdf(x, a, b, p, q):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lz = _safe_log(x) - np.log(b)
        v = (np.log(a) - np.log(b) - gammaln(p) - gammaln(q) + gammaln(p + q)
             + (a * p - 1.0) * lz - (p + q) * np.logaddexp(0.0, a * lz))
    return np.where(np.asarray(x, float) > 0, v, -np.inf)


def gb2_F(x, a, b, p, q):
    x = np.asarray(x, float)
    b = np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lz = np.log(np.where(x > 0, x, 1.0)) - np.log(b)
        t = expit(np.clip(a * lz, -745.0, 745.0))
        F = betainc(p, q, np.clip(t, 0.0, 1.0))
    return np.where(x > 0, F, 0.0)


def gamma_lpdf(x, k, theta):
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = ((k - 1.0) * _safe_log(x) - x / theta - gammaln(k) - k * np.log(theta))
    return np.where(x > 0, v, -np.inf)


def gamma_F(x, k, theta):
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = gammainc(k, np.where(x > 0, x, 0.0) / theta)
    return np.where(x > 0, F, 0.0)


def weibull_lpdf(x, k, lam):
    """Single definition.  Includes -log(lam)."""
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lz = _safe_log(x) - np.log(lam)
        v = (np.log(k) - np.log(lam) + (k - 1.0) * lz
             - np.exp(np.clip(k * lz, -700.0, 700.0)))
    return np.where(x > 0, v, -np.inf)


def weibull_F(x, k, lam):
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        z = (np.where(x > 0, x, 0.0) / lam) ** k
        F = -np.expm1(-z)
    return np.where(x > 0, F, 0.0)


def gengamma_lpdf(x, a, d, p):
    """Stacy: p x^(d-1) / (a^d Gamma(d/p)) exp(-(x/a)^p)."""
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        z = np.clip((np.where(x > 0, x, 1.0) / a) ** p, 0.0, 700.0)
        v = (np.log(p) - d * np.log(a) - gammaln(d / p)
             + (d - 1.0) * _safe_log(x) - z)
    return np.where(x > 0, v, -np.inf)


def gengamma_F(x, a, d, p):
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        z = np.clip((np.where(x > 0, x, 0.0) / a) ** p, 0.0, None)
        F = gammainc(d / p, z)
    return np.where(x > 0, F, 0.0)


# =============================================================================
# 3. families
# =============================================================================
FAMILIES = {
    "gb2": dict(names=("a", "b", "p", "q"),
                logpdf=lambda x, c: gb2_lpdf(x, c["a"], c["b"], c["p"], c["q"]),
                cdf=lambda x, c: gb2_F(x, c["a"], c["b"], c["p"], c["q"]),
                mean_log=lambda c: (np.log(c["b"]) + (digamma(c["p"])
                                     - digamma(c["q"])) / c["a"])),
    "gamma": dict(names=("k", "theta"),
                  logpdf=lambda x, c: gamma_lpdf(x, c["k"], c["theta"]),
                  cdf=lambda x, c: gamma_F(x, c["k"], c["theta"]),
                  mean_log=lambda c: digamma(c["k"]) + np.log(c["theta"])),
    "weibull": dict(names=("k", "lam"),
                    logpdf=lambda x, c: weibull_lpdf(x, c["k"], c["lam"]),
                    cdf=lambda x, c: weibull_F(x, c["k"], c["lam"]),
                    mean_log=lambda c: np.log(c["lam"]) - EULER / c["k"]),
    "gg": dict(names=("a", "d", "p"),
               logpdf=lambda x, c: gengamma_lpdf(x, c["a"], c["d"], c["p"]),
               cdf=lambda x, c: gengamma_F(x, c["a"], c["d"], c["p"]),
               mean_log=lambda c: np.log(c["a"]) + digamma(c["d"] / c["p"]) / c["p"]),
}

SCALE_NAMES = {"gb2": ("b",), "gamma": ("theta",),
               "weibull": ("lam",), "gg": ("a",)}


# =============================================================================
# 4. specifications
# =============================================================================
MODEL_SPECS = {
    # ---- main specifications ------------------------------------------------
    # Fix Distribution:  FD    ----   Partialli Conditioned:    PC
    # Fully Conditioned: FC    ----   Conditioned:              C
    "FD":        dict(family="gb2", K=2, vary=(), deg=1,
                      fit=dict(n_runs=3, n_particles=50, max_iter=150)),
    "PC":        dict(family="gb2", K=2, vary=("b",), deg=1,
                      fit=dict(n_runs=3, n_particles=50, max_iter=150)),
    "PC-Q":      dict(family="gb2", K=2, vary=("b",), deg=2,
                      fit=dict(n_runs=3, n_particles=50, max_iter=150)),
    "FC":        dict(family="gb2", K=2, vary=("a", "b", "p", "q"), deg=1,
                      fit=dict(n_runs=3, n_particles=80, max_iter=250)),
    "H-GB2":     dict(family="gb2", K=1, vary=("a", "b", "p", "q"), deg=1,
                      fit=dict(n_runs=3, n_particles=60, max_iter=250)),
    "C-Gamma":   dict(family="gamma", K=1, vary=("k", "theta"), deg=1,
                      fit=dict(n_runs=3, n_particles=50, max_iter=150)),
    "C-Weibull": dict(family="weibull", K=1, vary=("k", "lam"), deg=1,
                      fit=dict(n_runs=3, n_particles=50, max_iter=150)),
    # ---- FD-family variants (distribution comparison) ----------------------
    "FD-Gamma":   dict(family="gamma", K=2, vary=(), deg=1,
                       fit=dict(n_runs=5, n_particles=60, max_iter=200)),
    "FD-Weibull": dict(family="weibull", K=2, vary=(), deg=1,
                       fit=dict(n_runs=5, n_particles=60, max_iter=200)),
    "FD-GG":      dict(family="gg", K=2, vary=(), deg=1,
                       fit=dict(n_runs=5, n_particles=80, max_iter=250)),
}


def spec_for(name):
    if name not in MODEL_SPECS:
        raise KeyError(f"unknown specification {name!r}; "
                       f"choose from {sorted(MODEL_SPECS)}")
    return dict(MODEL_SPECS[name])


def n_params(spec):
    d = spec["deg"]
    n = spec["K"] * sum((d + 1) if nm in spec["vary"] else 1
                        for nm in FAMILIES[spec["family"]]["names"])
    n += (2 if spec["K"] == 2 else 0)
    if spec["K"] == 2 and spec.get("kappa_fixed") is not None:
        n -= 1
    return n


def param_names(spec):
    d = spec["deg"]
    out = []
    for comp in range(1, spec["K"] + 1):
        for nm in FAMILIES[spec["family"]]["names"]:
            if nm in spec["vary"]:
                out += [f"{nm}{comp}_0", f"{nm}{comp}_1"]
                if d >= 2:
                    out.append(f"{nm}{comp}_2")
            else:
                out.append(f"{nm}{comp}")
    if spec["K"] == 2:
        out.append("r_agc")
        if spec.get("kappa_fixed") is None:
            out.append("kappa")
    return out


def unpack_arrays(spec, params, rssi, r_center):
    rssi = np.atleast_1d(np.asarray(rssi, float))
    rc = rssi - r_center
    names = FAMILIES[spec["family"]]["names"]
    d, idx, comps = spec["deg"], 0, []
    params = np.asarray(params, float)
    for _ in range(spec["K"]):
        comp = {}
        for nm in names:
            if nm in spec["vary"]:
                coef = params[idx:idx + d + 1]
                idx += d + 1
                lin = coef[0] + coef[1] * rc
                if d >= 2:
                    lin = lin + coef[2] * rc ** 2
                comp[nm] = np.exp(np.clip(lin, -20.0, 20.0))
            else:
                comp[nm] = np.full_like(rc, float(params[idx]))
                idx += 1
        comps.append(comp)
    if spec["K"] == 2:
        r_agc = float(params[idx])
        idx += 1
        kf = spec.get("kappa_fixed")
        kappa = float(kf) if kf is not None else float(params[idx])
        w = expit(np.clip(kappa * (rssi - r_agc), -500.0, 500.0))
    else:
        w = np.ones_like(rc)
    return comps, w


# =============================================================================
# 5. bounds / initialisation
# =============================================================================
PARAM_LIMITS = {
    "restricted": {"a": (0.5, 10.0), "p": (0.5, 20.0), "q": (0.5, 40.0),
                   "k": (0.1, 30.0), "d": (0.05, 50.0)},
    "legacy":     {"a": (0.1, 20.0), "p": (0.1, 20.0), "q": (0.1, 40.0),
                   "k": (0.1, 30.0), "d": (0.01, 100.0)},
}
QUAD_MAX = 0.02


def _scale_range(snr):
    pos = np.asarray(snr, float)
    pos = pos[pos > 0]
    if not len(pos):
        return 1e-3, 1.0
    lo = max(float(np.percentile(pos, 1)), 1e-9)
    hi = max(float(np.percentile(pos, 99)), lo * 10.0)
    return max(0.02 * lo, 1e-12), max(50.0 * hi, 1.0)


def _slope_max(name, family):
    return 1.5 if name in SCALE_NAMES[family] else 0.15


def _param_range(name, b_lo, b_hi, preset, family):
    if name in SCALE_NAMES[family]:
        return b_lo, b_hi
    return PARAM_LIMITS[preset][name]


def _param_init(name, b_mid, family):
    if name in SCALE_NAMES[family]:
        return b_mid
    return {"a": 1.5, "p": 2.0, "q": 4.0, "k": 1.5, "d": 1.5}[name]


def default_bounds(spec, rssi, snr, preset="restricted"):
    rssi = np.asarray(rssi, float)
    fam = spec["family"]
    b_lo, b_hi = _scale_range(snr)
    d = spec["deg"]
    box = []
    for _ in range(spec["K"]):
        for nm in FAMILIES[fam]["names"]:
            lo, hi = _param_range(nm, b_lo, b_hi, preset, fam)
            if nm in spec["vary"]:
                box.append((float(np.log(lo)), float(np.log(hi))))
                s = _slope_max(nm, fam)
                box.append((-s, s))
                if d >= 2:
                    box.append((-QUAD_MAX, QUAD_MAX))
            else:
                box.append((lo, hi))
    if spec["K"] == 2:
        lo_r, hi_r = float(rssi.min()) + 2.0, float(rssi.max()) - 2.0
        if lo_r >= hi_r:
            lo_r, hi_r = float(rssi.min()) - 0.5, float(rssi.max()) + 0.5
        box.append((lo_r, hi_r))
        if spec.get("kappa_fixed") is None:
            box.append((-5.0, -0.1))
    return box


def initial_guess(spec, rssi, snr, preset="restricted"):
    rssi = np.asarray(rssi, float)
    fam = spec["family"]
    b_lo, b_hi = _scale_range(snr)
    b_mid = float(np.clip(np.sqrt(max(b_lo, 1e-12) * max(b_hi, 1e-6)),
                          b_lo, b_hi))
    d = spec["deg"]
    p = []
    for _ in range(spec["K"]):
        for nm in FAMILIES[fam]["names"]:
            if nm in spec["vary"]:
                p.append(np.log(_param_init(nm, b_mid, fam)))
                p += [0.0] * d
            else:
                p.append(_param_init(nm, b_mid, fam))
    if spec["K"] == 2:
        p.append(float(np.median(rssi)))
        if spec.get("kappa_fixed") is None:
            p.append(-1.0)
    return np.array(p, float)


# =============================================================================
# 6. likelihood
# =============================================================================
def model_negloglik(spec, params, rssi, snr, r_center, penalise=True):
    comps, w = unpack_arrays(spec, params, rssi, r_center)
    fam = FAMILIES[spec["family"]]
    terms = []
    for k, comp in enumerate(comps):
        lf = fam["logpdf"](snr, comp)
        if spec["K"] == 2:
            lf = lf + np.log(np.clip(w if k == 0 else 1.0 - w, 1e-300, 1.0))
        terms.append(lf)
    lm = terms[0] if len(terms) == 1 else np.logaddexp(terms[0], terms[1])
    if not np.all(np.isfinite(lm)):
        return np.inf, np.inf
    nll = -float(np.sum(lm))
    pen = 0.0
    if penalise and spec["family"] == "gb2":
        for comp in comps:
            aq = float(np.min(comp["a"] * comp["q"]))
            if aq < 2.0:
                pen += PENALTY * (2.0 - aq) ** 2
    return nll, pen


def objective(spec, rssi, snr, r_center):
    def f(q):
        nll, pen = model_negloglik(spec, q, rssi, snr, r_center)
        v = nll + pen
        return v if np.isfinite(v) else np.inf
    return f


# =============================================================================
# 7. PSO
# =============================================================================
class PSO:
    def __init__(self, objective, bounds, n_particles=50, max_iter=150,
                 w=0.72, c1=1.49, c2=1.49, seed=0, stall_iter=None):
        self.objective = objective
        self.bounds = np.asarray(bounds, float)
        self.n_particles = int(n_particles)
        self.max_iter = int(max_iter)
        self.w, self.c1, self.c2 = w, c1, c2
        self.rng = np.random.default_rng(seed)
        self.stall_iter = stall_iter if stall_iter is not None else max_iter
        self.dim = self.bounds.shape[0]
        self.pos = self.vel = self.pbest_pos = self.pbest_val = None
        self.gbest_pos, self.gbest_val = None, np.inf

    def initialize(self, init_pos=None):
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        span = hi - lo
        pos = self.rng.uniform(lo, hi, (self.n_particles, self.dim))
        if init_pos is not None:
            pos[0] = np.clip(init_pos, lo, hi)
            for i in range(1, self.n_particles):
                pos[i] = np.clip(np.asarray(init_pos, float)
                                 + self.rng.normal(0.0, 0.10 * span, self.dim),
                                 lo, hi)
        self.pos = pos
        self.vel = self.rng.uniform(-1, 1, (self.n_particles, self.dim)) * span * 0.1
        self.pbest_pos = self.pos.copy()
        vals = np.array([self.objective(p) for p in self.pos], float)
        vals[~np.isfinite(vals)] = np.inf
        self.pbest_val = vals
        j = int(np.argmin(vals))
        self.gbest_pos, self.gbest_val = self.pbest_pos[j].copy(), float(vals[j])
        return self

    def optimize(self):
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        stall = 0
        for _ in range(self.max_iter):
            r1 = self.rng.random((self.n_particles, self.dim))
            r2 = self.rng.random((self.n_particles, self.dim))
            self.vel = (self.w * self.vel
                        + self.c1 * r1 * (self.pbest_pos - self.pos)
                        + self.c2 * r2 * (self.gbest_pos - self.pos))
            self.pos = np.clip(self.pos + self.vel, lo, hi)
            improved = False
            for i in range(self.n_particles):
                v = self.objective(self.pos[i])
                if np.isfinite(v) and v < self.pbest_val[i]:
                    self.pbest_val[i] = v
                    self.pbest_pos[i] = self.pos[i].copy()
                    if v < self.gbest_val:
                        self.gbest_val, self.gbest_pos = float(v), self.pos[i].copy()
                        improved = True
            stall = 0 if improved else stall + 1
            if stall >= self.stall_iter:
                break
        return self.gbest_pos, self.gbest_val, None


# =============================================================================
# 8. estimators
# =============================================================================
def _polish(obj, q, val, box, maxiter=3000):
    try:
        res = minimize(obj, q, method="L-BFGS-B", bounds=box,
                       options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-9))
        if np.isfinite(res.fun) and res.fun < val:
            return np.asarray(res.x, float), float(res.fun)
    except Exception:
        pass
    return np.asarray(q, float), float(val)


def _weighted_gb2(x, w, preset, x0, maxiter=800):
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    s = w.sum()
    w = w / s if s > 0 else np.full(len(w), 1.0 / len(w))
    lo, hi = _scale_range(x)
    lim = PARAM_LIMITS[preset]
    box = [(lim["a"][0], lim["a"][1]), (lo, hi),
           (lim["p"][0], lim["p"][1]), (lim["q"][0], lim["q"][1])]
    x0 = np.clip(np.asarray(x0, float), [b[0] for b in box], [b[1] for b in box])

    def nll(th):
        lp = gb2_lpdf(x, th[0], th[1], th[2], th[3])
        if not np.all(np.isfinite(lp)):
            return np.inf
        v = -float(np.sum(w * lp))
        aq = th[0] * th[3]
        return v + (PENALTY * (2 - aq) ** 2 if aq < 2 else 0.0)

    res = minimize(nll, x0, method="L-BFGS-B", bounds=box,
                   options=dict(maxiter=maxiter, ftol=1e-12))
    return res.x, res.fun


def _fit_gate(r, resp):
    r = np.asarray(r, float)
    y = np.asarray(resp, float)

    def nll(th):
        z = np.clip(th[0] + th[1] * r, -500, 500)
        return -float(np.sum(y * z - np.logaddexp(0.0, z)))

    res = minimize(nll, np.array([0.0, -1.0]), method="L-BFGS-B",
                   bounds=[(-2000, 2000), (-50.0, -1e-3)])
    return float(res.x[0]), float(res.x[1])


def em_fit(spec, rssi, snr, r_center=None, max_iter=200, preset="restricted",
           seed=0, tol=1e-8, **kw):
    """Two-component EM with logistic gating.  FD only."""
    if not (spec["family"] == "gb2" and spec["K"] == 2 and len(spec["vary"]) == 0):
        raise ValueError("em_fit supports only FD (GB2 components)")
    rssi = np.asarray(rssi, float)
    snr = np.asarray(snr, float)
    if r_center is None:
        r_center = rssi_to_rcenter(rssi)

    p0 = initial_guess(spec, rssi, snr, preset)
    th1, th2 = np.array(p0[0:4], float), np.array(p0[4:8], float)
    ragc0 = float(p0[8])
    kap = -1.0
    alpha = -kap * ragc0
    prev, hist = np.inf, []

    for it in range(int(max_iter)):
        w = expit(np.clip(alpha + kap * rssi, -500, 500))
        A = np.log(np.clip(w, 1e-300, 1)) + gb2_lpdf(snr, *th1)
        B = np.log(np.clip(1 - w, 1e-300, 1)) + gb2_lpdf(snr, *th2)
        m = np.logaddexp(A, B)
        nll = -float(np.sum(m))
        r1 = np.exp(A - m)
        th1, _ = _weighted_gb2(snr, r1, preset, th1)
        th2, _ = _weighted_gb2(snr, 1 - r1, preset, th2)
        alpha, kap = _fit_gate(rssi, r1)
        if abs(kap) < 1e-6:
            kap = -1e-3
        hist.append(nll)
        if it > 5 and abs(prev - nll) <= tol * max(1.0, abs(prev)):
            break
        prev = nll

    params = np.array([*th1, *th2, -alpha / kap, kap], float)
    nll, pen = model_negloglik(spec, params, rssi, snr, r_center)
    return dict(params=params, nll_data=float(nll), penalty=float(pen),
                nll_penalised=float(nll + pen), run_nlls=[float(nll)],
                degenerate_flags=[False], degenerate_all=False,
                r_center=float(r_center), k=n_params(spec), spec=spec,
                preset=preset, method="EM", nll_history=hist,
                budget=dict(n_runs=1, n_particles=0, max_iter=int(max_iter)),
                seed=seed)


def fit_comp(spec, rssi, snr, *, r_center=None, method="PSO+LB",
             n_runs=None, n_particles=None, max_iter=None, seed=0,
             bounds=None, warm_start=None, preset="restricted",
             check_degeneracy=True, allow_degenerate=False, diversify=True,
             diagnose=True, min_ratio=0.3, verbose=False):
    """Multi-start fit.  method in {PSO, PSO+LB, L-BFGS-B, EM}."""
    rssi = np.asarray(rssi, float)
    snr = np.asarray(snr, float)
    snr_db = to_db(snr)
    if r_center is None:
        r_center = rssi_to_rcenter(rssi)

    dflt = spec.get("fit", {})
    n_runs = dflt.get("n_runs", 3) if n_runs is None else n_runs
    n_particles = dflt.get("n_particles", 50) if n_particles is None else n_particles
    max_iter = dflt.get("max_iter", 150) if max_iter is None else max_iter

    if method == "EM":
        out = em_fit(spec, rssi, snr, r_center=r_center, max_iter=max_iter,
                     preset=preset, seed=seed)
        if diagnose:
            out["widths"] = width_table(spec, out["params"], rssi, snr_db, r_center)
        return out

    box = bounds if bounds is not None else default_bounds(spec, rssi, snr, preset)
    lo = np.array([b[0] for b in box])
    hi = np.array([b[1] for b in box])
    start0 = np.clip(initial_guess(spec, rssi, snr, preset) if warm_start is None
                     else np.asarray(warm_start, float), lo, hi)
    obj = objective(spec, rssi, snr, r_center)
    rng = np.random.default_rng(seed)

    runs, flags, cand = [], [], []
    for k in range(int(n_runs)):
        if k == 0:
            s = start0.copy()
        elif diversify:
            s = rng.uniform(lo, hi)
        else:
            s = np.clip(start0 + rng.normal(0, 0.10 * (1 + k), len(start0)),
                        lo, hi)

        if method in ("PSO", "PSO+LB"):
            pso = PSO(obj, box, n_particles=n_particles, max_iter=max_iter,
                      seed=seed + 7919 * k)
            pso.initialize(init_pos=s)
            q, val, _ = pso.optimize()
            if method == "PSO+LB":
                q, val = _polish(obj, q, val, box)
        elif method == "L-BFGS-B":
            q, val = _polish(obj, np.clip(s, lo, hi), np.inf, box)
        else:
            raise ValueError(f"unknown method {method!r}")

        degen = False
        if check_degeneracy and not allow_degenerate and np.isfinite(val):
            degen = is_degenerate(spec, q, rssi, snr_db, r_center, min_ratio=min_ratio)
        runs.append(float(val))
        flags.append(bool(degen))
        cand.append((bool(degen), float(val), np.asarray(q, float).copy()))
        if verbose:
            print(f"    run {k+1}/{n_runs}: nll={val:.2f}"
                  f"{'  [DEGENERATE]' if degen else ''}")

    ok = [c for c in cand if not c[0] and np.isfinite(c[1])]
    all_degen = False
    if not ok:
        all_degen = True
        ok = [c for c in cand if np.isfinite(c[1])]
    if not ok:
        raise RuntimeError("fit_comp: all runs non-finite")

    _, best_val, best_q = min(ok, key=lambda c: c[1])
    nll, pen = model_negloglik(spec, best_q, rssi, snr, r_center)
    out = dict(params=best_q, nll_data=float(nll), penalty=float(pen),
               nll_penalised=float(nll + pen), run_nlls=runs,
               degenerate_flags=flags, degenerate_all=all_degen,
               r_center=float(r_center), k=n_params(spec), spec=spec,
               preset=preset, method=method,
               budget=dict(n_runs=n_runs, n_particles=n_particles,
                           max_iter=max_iter), seed=seed)
    if diagnose:
        out["widths"] = width_table(spec, best_q, rssi, snr_db, r_center)
    return out


def pso_fit(spec, rssi, snr, **kw):
    return fit_comp(spec, rssi, snr, method="PSO", **kw)


def pso_lb_fit(spec, rssi, snr, **kw):
    return fit_comp(spec, rssi, snr, method="PSO+LB", **kw)


def lb_fit(spec, rssi, snr, **kw):
    kw.setdefault("diagnose", False)
    return fit_comp(spec, rssi, snr, method="L-BFGS-B", **kw)


# =============================================================================
# 9. diagnostics
# =============================================================================
def empirical_width(rssi, snr_db, r0, band=3.0, min_n=30):
    rssi = np.asarray(rssi, float)
    snr_db = np.asarray(snr_db, float)
    m = np.abs(rssi - r0) <= band
    if m.sum() < min_n:
        order = np.argsort(np.abs(rssi - r0))[:max(min_n, 50)]
        m = np.zeros(len(rssi), bool)
        m[order] = True
    y = snr_db[m]
    if len(y) < 5:
        return dict(n=int(len(y)), mean=np.nan, sd=np.nan, iqr=np.nan)
    q25, q50, q75 = np.percentile(y, [25, 50, 75])
    return dict(n=int(len(y)), mean=float(np.mean(y)),
                sd=float(np.std(y, ddof=1)), iqr=float(q75 - q25))


def empirical_iqr_detrended(rssi, snr_db, r0, band=1.0, min_n=60):
    rssi = np.asarray(rssi, float)
    snr_db = np.asarray(snr_db, float)
    m = np.abs(rssi - r0) <= band
    if m.sum() < min_n:
        return np.nan
    x, y = rssi[m], snr_db[m]
    b1, b0 = np.polyfit(x, y, 1)
    return float(np.subtract(*np.percentile(y - (b0 + b1 * x), [75, 25])))


def _conditional_pdf_on_grid(spec, params, r_val, r_center, grid):
    comps, w = unpack_arrays(spec, params, np.array([r_val]), r_center)
    fam = FAMILIES[spec["family"]]
    x = grid[None, :]
    wv = float(np.asarray(w).ravel()[0])
    terms = []
    for k, comp in enumerate(comps):
        c = {nm: np.asarray(v, float)[:, None] for nm, v in comp.items()}
        lf = fam["logpdf"](x, c)
        if spec["K"] == 2:
            lf = lf + np.log(max(wv if k == 0 else 1.0 - wv, 1e-300))
        terms.append(lf)
    lm = terms[0] if len(terms) == 1 else np.logaddexp(terms[0], terms[1])
    return np.exp(lm.ravel())


def model_width(spec, params, rssi, snr_db, r0, r_center, n_grid=400):
    lin = from_db(snr_db)
    lo = max(float(np.percentile(lin, 0.1)) * 0.2, 1e-12)
    hi = float(np.percentile(lin, 99.9)) * 1.2
    if not np.isfinite(hi) or hi <= lo:
        return dict(iqr=np.nan, q25=np.nan, q50=np.nan, q75=np.nan, mass=np.nan)
    grid = np.linspace(lo, hi, n_grid)
    pdf = _conditional_pdf_on_grid(spec, params, r0, r_center, grid)
    mass = float(_trapz(pdf, grid))
    if not np.isfinite(mass) or mass <= 0:
        return dict(iqr=np.nan, q25=np.nan, q50=np.nan, q75=np.nan, mass=mass)
    cdf = np.maximum.accumulate(np.clip(
        cumulative_trapezoid(pdf, grid, initial=0.0) / mass, 0.0, 1.0))
    q = to_db(np.interp([0.25, 0.5, 0.75], cdf, grid))
    return dict(q25=float(q[0]), q50=float(q[1]), q75=float(q[2]),
                iqr=float(q[2] - q[0]), mass=mass)


def width_table(spec, params, rssi, snr_db, r_center,
                pcts=(10, 30, 50, 70, 90), band=3.0):
    rows = []
    for p in pcts:
        r0 = float(np.percentile(rssi, p))
        emp = empirical_width(rssi, snr_db, r0, band=band)
        mod = model_width(spec, params, rssi, snr_db, r0, r_center)
        ratio = (mod["iqr"] / emp["iqr"]
                 if emp["iqr"] and emp["iqr"] > 0 and np.isfinite(mod["iqr"]) else np.nan)
        rows.append(dict(pct=p, r0=r0, n=emp["n"], emp_sd=emp["sd"],
                         emp_iqr=emp["iqr"],
                         emp_iqr_detrended=empirical_iqr_detrended(rssi, snr_db, r0),
                         mod_iqr=mod["iqr"], mass=mod["mass"], ratio=ratio))
    return rows


def is_degenerate(spec, params, rssi, snr_db, r_center, min_ratio=0.3,
                  pcts=(10, 30, 50, 70, 90), band=3.0):
    bad = 0
    for p in pcts:
        r0 = float(np.percentile(rssi, p))
        emp = empirical_width(rssi, snr_db, r0, band=band)
        mod = model_width(spec, params, rssi, snr_db, r0, r_center)
        if emp["iqr"] and emp["iqr"] > 0 and np.isfinite(mod["iqr"]):
            if mod["iqr"] < min_ratio * emp["iqr"]:
                bad += 1
    return bad >= 2


def bound_hits(spec, params, rssi, snr, preset="restricted", rtol=1e-3):
    """Parameters sitting on a box bound, given the actual data range."""
    box = default_bounds(spec, rssi, snr, preset)
    names = param_names(spec)
    hits = []
    for nm, v, (lo, hi) in zip(names, np.asarray(params, float), box):
        if nm == "r_agc":
            continue
        if abs(v - lo) <= rtol * max(1.0, abs(lo)) or \
           abs(v - hi) <= rtol * max(1.0, abs(hi)):
            hits.append((nm, float(v), float(lo), float(hi)))
    return hits


# =============================================================================
# 10. metrics
# =============================================================================
def cond_nll_obs(spec, params, rssi, snr, r_center):
    comps, w = unpack_arrays(spec, params, rssi, r_center)
    fam = FAMILIES[spec["family"]]
    terms = []
    for k, comp in enumerate(comps):
        lf = fam["logpdf"](snr, comp)
        if spec["K"] == 2:
            lf = lf + np.log(np.clip(w if k == 0 else 1.0 - w, 1e-300, 1.0))
        terms.append(lf)
    lm = terms[0] if len(terms) == 1 else np.logaddexp(terms[0], terms[1])
    return float(-np.mean(lm))


def marginal_logpdf_at(spec, params, rssi_cov, x, r_center, chunk=256):
    rssi_cov = np.asarray(rssi_cov, float)
    x = np.asarray(x, float)
    n = len(rssi_cov)
    xx = x[None, :]
    acc = np.full(x.shape, -np.inf)
    fam = FAMILIES[spec["family"]]
    for s0 in range(0, n, chunk):
        comps, w = unpack_arrays(spec, params, rssi_cov[s0:s0 + chunk], r_center)
        wc = np.asarray(w, float)[:, None]
        terms = []
        for k, comp in enumerate(comps):
            c = {nm: np.asarray(v, float)[:, None] for nm, v in comp.items()}
            lf = fam["logpdf"](xx, c)
            if spec["K"] == 2:
                lf = lf + np.log(np.clip(wc if k == 0 else 1.0 - wc, 1e-300, 1.0))
            terms.append(lf)
        lm = terms[0] if len(terms) == 1 else np.logaddexp(terms[0], terms[1])
        acc = np.logaddexp(acc, logsumexp(lm, axis=0))
    return acc - np.log(n)


def marginal_cdf_at(spec, params, rssi_cov, x, r_center, chunk=256):
    rssi_cov = np.asarray(rssi_cov, float)
    x = np.asarray(x, float)
    n = len(rssi_cov)
    xx = x[None, :]
    acc = np.zeros(x.shape)
    fam = FAMILIES[spec["family"]]
    for s0 in range(0, n, chunk):
        comps, w = unpack_arrays(spec, params, rssi_cov[s0:s0 + chunk], r_center)
        wc = np.asarray(w, float)[:, None]
        for k, comp in enumerate(comps):
            c = {nm: np.asarray(v, float)[:, None] for nm, v in comp.items()}
            acc += np.sum((wc if k == 0 else 1.0 - wc) * fam["cdf"](xx, c), axis=0)
    return acc / n


def marginal_nll_obs(spec, params, rssi_cov, snr_eval, r_center, chunk=256):
    return float(-np.mean(marginal_logpdf_at(spec, params, rssi_cov, snr_eval,
                                             r_center, chunk)))


def marginal_ks(spec, params, rssi_cov, snr_eval, r_center, n_grid=600):
    snr_eval = np.asarray(snr_eval, float)
    hi = float(np.percentile(snr_eval, 99.5)) * 1.05
    grid = np.linspace(max(hi * 1e-6, 1e-9), hi, n_grid)
    F = marginal_cdf_at(spec, params, rssi_cov, grid, r_center)
    emp = np.sort(snr_eval)
    ecdf = np.arange(1, len(emp) + 1) / len(emp)
    return float(np.max(np.abs(np.interp(emp, grid, F) - ecdf)))


def aic_bic(nll_total, k, n):
    return 2.0 * k + 2.0 * nll_total, k * np.log(n) + 2.0 * nll_total


def mean_db(spec, params, rssi, r_center):
    comps, w = unpack_arrays(spec, params, rssi, r_center)
    fam = FAMILIES[spec["family"]]
    mu = [10.0 / LOG10 * fam["mean_log"](c) for c in comps]
    return mu[0] if spec["K"] == 1 else w * mu[0] + (1.0 - w) * mu[1]


def cond_quantiles(spec, params, rssi_query, taus, r_center, snr_ref,
                   n_grid=400, chunk=512):
    rssi_query = np.asarray(rssi_query, float)
    taus = np.atleast_1d(np.asarray(taus, float))
    lin = from_db(snr_ref)
    lo = max(float(np.percentile(lin, 0.1)) * 0.2, 1e-12)
    hi = float(np.percentile(lin, 99.9)) * 1.2
    grid = np.linspace(lo, hi, n_grid)
    out = np.full((len(taus), len(rssi_query)), np.nan)
    fam = FAMILIES[spec["family"]]
    for s0 in range(0, len(rssi_query), chunk):
        rr = rssi_query[s0:s0 + chunk]
        comps, w = unpack_arrays(spec, params, rr, r_center)
        wc = np.asarray(w, float)[:, None]
        terms = []
        for k, comp in enumerate(comps):
            c = {nm: np.asarray(v, float)[:, None] for nm, v in comp.items()}
            lf = fam["logpdf"](grid[None, :], c)
            if spec["K"] == 2:
                lf = lf + np.log(np.clip(wc if k == 0 else 1.0 - wc, 1e-300, 1.0))
            terms.append(lf)
        lm = terms[0] if len(terms) == 1 else np.logaddexp(terms[0], terms[1])
        pdf = np.exp(lm)
        mass = _trapz(pdf, grid, axis=1)
        mass = np.where(np.isfinite(mass) & (mass > 0), mass, 1.0)
        pdf = pdf / mass[:, None]
        cdf = np.clip(cumulative_trapezoid(pdf, grid, axis=1, initial=0.0), 0, 1)
        for i, tau in enumerate(taus):
            for j in range(len(rr)):
                out[i, s0 + j] = to_db(np.interp(tau, cdf[j], grid))
    return out


# =============================================================================
# 11. cross-validation
# =============================================================================
def stratified_folds(rssi, k=10, n_bins=20, seed=42):
    rssi = np.asarray(rssi, float)
    qs = np.quantile(rssi, np.linspace(0, 1, n_bins + 1))
    qs[0] -= 1e-9
    qs[-1] += 1e-9
    bin_id = np.clip(np.digitize(rssi, qs[1:-1]), 0, n_bins - 1)
    rng = np.random.default_rng(seed)
    fold = np.empty(len(rssi), int)
    for b in range(n_bins):
        idx = np.where(bin_id == b)[0]
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


def cross_validate_comp(spec, rssi, snr, fold, *, r_center=None, fit_kw=None):
    rssi = np.asarray(rssi, float)
    snr = np.asarray(snr, float)
    if r_center is None:
        r_center = rssi_to_rcenter(rssi)
    fit_kw = dict(fit_kw or {})
    rows = []
    for f in np.unique(fold):
        te = fold == f
        tr = ~te
        r = fit_comp(spec, rssi[tr], snr[tr], r_center=r_center, **fit_kw)
        p = r["params"]
        rows.append(dict(
            fold=int(f), n_train=int(tr.sum()), n_test=int(te.sum()),
            cond_train=cond_nll_obs(spec, p, rssi[tr], snr[tr], r_center),
            cond_test=cond_nll_obs(spec, p, rssi[te], snr[te], r_center),
            marg_train=marginal_nll_obs(spec, p, rssi[tr], snr[tr], r_center),
            marg_test=marginal_nll_obs(spec, p, rssi[tr], snr[te], r_center),
            ks_test=marginal_ks(spec, p, rssi[tr], snr[te], r_center),
            penalty=r["penalty"], degenerate_all=r["degenerate_all"]))
    return rows


def summarise_cv(rows, key):
    v = np.array([r[key] for r in rows if np.isfinite(r[key])], float)
    if not len(v):
        return np.nan, np.nan
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)


def paired_fold_test(rows_a, rows_b, key="cond_test"):
    from scipy.stats import t as tdist
    a = np.array([r[key] for r in rows_a], float)
    b = np.array([r[key] for r in rows_b], float)
    d = a - b
    n = len(d)
    if n < 2:
        return np.nan, np.nan
    sd = d.std(ddof=1)
    if sd == 0:
        return np.inf, 0.0
    t = d.mean() / (sd / np.sqrt(n))
    return float(t), float(2 * tdist.sf(abs(t), n - 1))


# =============================================================================
# 12. GB2 lookup-table mixture
# =============================================================================
def fit_gb2_lut(rssi, snr, n_bins=12, min_count=200, preset="restricted",
                verbose=False):
    rssi = np.asarray(rssi, float)
    snr = np.asarray(snr, float)
    qs = np.quantile(rssi, np.linspace(0, 1, n_bins + 1))
    centres, weights, pars = [], [], []
    for i in range(n_bins):
        m = ((rssi >= qs[i]) & (rssi <= qs[i + 1])) if i == n_bins - 1 \
            else ((rssi >= qs[i]) & (rssi < qs[i + 1]))
        if m.sum() < min_count:
            continue
        th, _ = _weighted_gb2(snr[m], np.ones(int(m.sum())), preset,
                              np.array([1.5, np.median(snr[m]), 2.0, 4.0]))
        centres.append(float(np.mean(rssi[m])))
        weights.append(float(m.sum()))
        pars.append(th)
        if verbose:
            print(f"    bin {i:2d} r={centres[-1]:8.2f} n={int(m.sum()):5d}")
    if not pars:
        raise RuntimeError("fit_gb2_lut: no bin fitted")
    w = np.asarray(weights, float)
    return dict(r_centres=np.asarray(centres), weights=w / w.sum(),
                params=np.asarray(pars), n_bins=n_bins,
                r_center=rssi_to_rcenter(rssi))


def lut_marginal_logpdf(lut, x):
    x = np.asarray(x, float)
    return logsumexp(np.vstack([np.log(w) + gb2_lpdf(x, *th)
                                for w, th in zip(lut["weights"], lut["params"])]),
                     axis=0)


def lut_metrics(lut, snr_eval):
    snr_eval = np.asarray(snr_eval, float)
    nll = float(-np.mean(lut_marginal_logpdf(lut, snr_eval)))
    hi = float(np.percentile(snr_eval, 99.5)) * 1.05
    grid = np.linspace(max(hi * 1e-6, 1e-9), hi, 600)
    F = np.exp(logsumexp(np.vstack(
        [np.log(w) + np.log(np.clip(gb2_F(grid, *th), 1e-300, None))
         for w, th in zip(lut["weights"], lut["params"])]), axis=0))
    emp = np.sort(snr_eval)
    ecdf = np.arange(1, len(emp) + 1) / len(emp)
    ks = float(np.max(np.abs(np.interp(emp, grid, F) - ecdf)))
    k = 5 * len(lut["params"])
    aic, bic = aic_bic(nll * len(snr_eval), k, len(snr_eval))
    return dict(marg_obs=nll, ks=ks, aic=aic, bic=bic, k=k,
                n_bins=len(lut["params"]))


# =============================================================================
# 13. quantile regression
# =============================================================================
def bspline_basis(x, xmin, xmax, df=12, degree=3):
    from scipy.interpolate import BSpline
    x = np.asarray(x, float)
    n_interior = df - degree - 1
    if n_interior < 1:
        raise ValueError("df must exceed degree+1")
    qs = np.quantile(np.clip(x, xmin, xmax), np.linspace(0, 1, n_interior + 2))
    t = np.concatenate([[xmin] * (degree + 1), qs[1:-1], [xmax] * (degree + 1)])
    nb = len(t) - degree - 1
    return BSpline(t, np.eye(nb), degree, extrapolate=True)(np.clip(x, xmin, xmax))


def fit_quantile_regression(rssi, snr_db, taus=(0.1, 0.5, 0.9), df=12, degree=3):
    import statsmodels.api as sm
    rssi = np.asarray(rssi, float)
    y = np.asarray(snr_db, float)
    xmin, xmax = float(rssi.min()), float(rssi.max())
    B = bspline_basis(rssi, xmin, xmax, df=df, degree=degree)
    return {float(t): dict(params=np.asarray(sm.QuantReg(y, B).fit(q=t).params),
                           df=df, degree=degree, xmin=xmin, xmax=xmax)
            for t in taus}


def qr_predict(models, rssi):
    rssi = np.atleast_1d(np.asarray(rssi, float))
    out = {}
    for tau, m in models.items():
        B = bspline_basis(rssi, m["xmin"], m["xmax"], df=m["df"], degree=m["degree"])
        out[float(tau)] = B @ np.asarray(m["params"], float)
    return out


def pinball(y, q, tau):
    d = np.asarray(y, float) - np.asarray(q, float)
    return float(np.mean(np.maximum(tau * d, (tau - 1.0) * d)))


def coverage(y, q):
    return float(np.mean(np.asarray(y, float) <= np.asarray(q, float)))


def coverage_by_quintile(rssi, y, q, n_bins=5):
    rssi = np.asarray(rssi, float)
    e = np.quantile(rssi, np.linspace(0, 1, n_bins + 1))
    out = []
    for i in range(n_bins):
        m = ((rssi >= e[i]) & (rssi <= e[i + 1])) if i == n_bins - 1 \
            else ((rssi >= e[i]) & (rssi < e[i + 1]))
        out.append(coverage(np.asarray(y)[m], np.asarray(q)[m]) if m.sum() else np.nan)
    return out


# =============================================================================
# 14. per-position fits
# =============================================================================
def fit_by_position(spec, df, global_params, r_center, min_n=100, n_runs=2,
                    preset="restricted", check_degeneracy=True, seed=0,
                    verbose=False):
    rows = []
    for (fl, dm), idx in df.groupby(["floor", "distance_m"]).groups.items():
        idx = np.asarray(idx)
        if len(idx) < min_n:
            continue
        r = df.loc[idx, "RSSI"].to_numpy(float)
        s = from_db(df.loc[idx, "SNR"].to_numpy(float))
        try:
            fit = fit_comp(spec, r, s, r_center=r_center, n_runs=n_runs,
                           warm_start=global_params, preset=preset,
                           check_degeneracy=check_degeneracy, diagnose=False,
                           seed=seed + len(rows))
        except Exception as exc:
            rows.append(dict(floor=int(fl), distance_m=float(dm), n=len(idx),
                             error=str(exc)))
            continue
        comps, w = unpack_arrays(spec, fit["params"], np.array([np.mean(r)]), r_center)
        row = dict(floor=int(fl), distance_m=float(dm), n=int(len(idx)),
                   cond_obs=cond_nll_obs(spec, fit["params"], r, s, r_center),
                   marg_obs=marginal_nll_obs(spec, fit["params"], r, s, r_center),
                   penalty=fit["penalty"], degenerate_all=fit["degenerate_all"],
                   w_at_mean=float(np.asarray(w).ravel()[0]),
                   params=[float(v) for v in fit["params"]])
        for i, comp in enumerate(comps):
            for nm, v in comp.items():
                row[f"{nm}{i+1}"] = float(np.asarray(v).ravel()[0])
        rows.append(row)
        if verbose:
            print(f"    floor {fl} / {dm} m  n={len(idx)}  cond={row['cond_obs']:.4f}")
    return rows


# =============================================================================
# 15. parameter profiling
# =============================================================================
def profile(spec, params, rssi, snr, r_center, idx, values,
            preset="restricted", bounds=None, maxiter=3000):
    """Profile the likelihood over params[idx], re-optimising all others.

    Returns a DataFrame with the profiled value, NLL per observation, and every
    parameter at each constrained optimum.
    """
    rssi = np.asarray(rssi, float)
    snr = np.asarray(snr, float)
    p0 = np.asarray(params, float)
    dim = p0.size
    box = np.array(bounds if bounds is not None
                   else default_bounds(spec, rssi, snr, preset))
    free = [i for i in range(dim) if i != idx]
    names = param_names(spec)
    out = []
    for val in values:
        def obj(z):
            p = p0.copy()
            p[idx] = val
            p[free] = z
            nll, pen = model_negloglik(spec, p, rssi, snr, r_center)
            return nll + pen
        res = minimize(obj, p0[free], method="L-BFGS-B",
                       bounds=[tuple(box[i]) for i in free],
                       options=dict(maxiter=maxiter, ftol=1e-12))
        full = p0.copy()
        full[idx] = val
        full[free] = res.x
        row = dict(value=float(val), nll_obs=float(res.fun) / len(rssi))
        row.update({nm: float(v) for nm, v in zip(names, full)})
        out.append(row)
    return pd.DataFrame(out)


# =============================================================================
# 16. estimator benchmark
# =============================================================================
_METHODS = ("PSO", "PSO+LB", "EM", "L-BFGS-B")


def benchmark_estimators(spec, rssi, snr, r_center=None, methods=_METHODS,
                         budgets=(100, 150), n_trials=50, n_particles=None,
                         preset="restricted", base_seed=0, verbose=True):
    rssi = np.asarray(rssi, float)
    snr = np.asarray(snr, float)
    if r_center is None:
        r_center = rssi_to_rcenter(rssi)
    n_particles = n_particles or spec.get("fit", {}).get("n_particles", 50)

    rows = []
    for Ti in budgets:
        for m in methods:
            if m == "EM" and not (spec["family"] == "gb2" and spec["K"] == 2
                                  and len(spec["vary"]) == 0):
                continue
            nlls, times = [], []
            for t in range(n_trials):
                t0 = time.perf_counter()
                try:
                    r = fit_comp(spec, rssi, snr, r_center=r_center, method=m,
                                 n_runs=1, n_particles=n_particles, max_iter=Ti,
                                 seed=base_seed + 1013 * t, preset=preset,
                                 check_degeneracy=False, diagnose=False)
                    nlls.append(r["nll_data"])
                except Exception:
                    nlls.append(np.nan)
                times.append(time.perf_counter() - t0)
            nlls = np.asarray(nlls, float)
            times = np.asarray(times, float)
            # rows.append(dict(method=m, budget=int(Ti),
            #                  nll_mean=float(np.nanmean(nlls)),
            #                  nll_sd=float(np.nanstd(nlls, ddof=1)),
            #                  time_mean=float(np.mean(times)),
            #                  time_sd=float(np.std(times, ddof=1)),
            #                  n_trials=int(n_trials)))
            rows.append(dict(method=m, budget=int(Ti),
                             nll_mean=float(np.nanmean(nlls)),
                             nll_min=float(np.nanmin(nlls)),
                             nll_median=float(np.nanmedian(nlls)),
                             nll_sd=float(np.nanstd(nlls, ddof=1)),
                             n_1nat=int(np.sum(nlls <= np.nanmin(nlls) + 1.0)),
                             n_nan=int(np.sum(~np.isfinite(nlls))),
                             time_mean=float(np.mean(times)),
                             time_sd=float(np.std(times, ddof=1)),
                             n_trials=int(n_trials)))

            if verbose:
                print(f"  {m:<9} Ti={Ti:<4d} NLL={rows[-1]['nll_mean']:.2f} "
                      f"({rows[-1]['nll_sd']:.2f}) t={rows[-1]['time_mean']:.1f}s")

    df = pd.DataFrame(rows)
    df["rel_time"] = np.nan
    for Ti in df.budget.unique():
        m = df.budget == Ti
        df.loc[m, "rel_time"] = df.loc[m, "time_mean"] / df.loc[m, "time_mean"].min()
    return df


# =============================================================================
# 17. plots
# =============================================================================
def plot_ecdf_pdf(fits, rssi, snr_db, r_center, save_prefix="Marginals",
                  bins=100, xmax=20.0, figsize=(13, 5), show=True):
    import matplotlib.pyplot as plt
    snr = from_db(snr_db)
    emp = np.sort(snr)
    ecdf = np.arange(1, len(emp) + 1) / len(emp)
    hi = float(np.percentile(snr, 99.5)) * 1.05
    grid = np.linspace(max(hi * 1e-6, 1e-9), hi, 600)
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    ax = axes[0]
    ax.step(emp, ecdf, "k-", lw=2.0, where="post", alpha=0.6, label="Empirical")
    for name, (spec, params) in fits.items():
        F = marginal_cdf_at(spec, params, rssi, grid, r_center)
        ks = float(np.max(np.abs(np.interp(emp, grid, F) - ecdf)))
        ax.plot(grid, F, lw=2.0, label=f"{name} (KS={ks:.3f})")
    ax.set_xlabel("SNR (linear)"); ax.set_ylabel("Cumulative probability")
    ax.set_xlim(0, xmax); ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.hist(snr, bins=bins, density=True, alpha=0.5, label="Empirical")
    for name, (spec, params) in fits.items():
        ax.plot(grid, np.exp(marginal_logpdf_at(spec, params, rssi, grid, r_center)),
                lw=2.2, label=name)
    ax.set_xlabel("SNR (linear)"); ax.set_ylabel("Probability density")
    ax.set_xlim(0, min(xmax, 15.0)); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_prefix:
        for ext in ("eps", "pdf", "png"):
            plt.savefig(f"{save_prefix}.{ext}", dpi=300, bbox_inches="tight")
    plt.show() if show else plt.close(fig)
    return fig


def plot_components(spec, params, snr_db, r_center, r0=None, save_prefix=None,
                    n_grid=600, show=True):
    import matplotlib.pyplot as plt
    r0 = float(np.median(snr_db)) if r0 is None else r0
    lin = from_db(snr_db)
    grid = np.linspace(max(float(np.percentile(lin, 0.1)) * 0.2, 1e-12),
                       float(np.percentile(lin, 99.9)) * 1.2, n_grid)
    comps, w = unpack_arrays(spec, params, np.array([r0]), r_center)
    wv = float(np.asarray(w).ravel()[0])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, comp in enumerate(comps):
        c = {nm: np.asarray(v, float) for nm, v in comp.items()}
        pdf = np.exp(FAMILIES[spec["family"]]["logpdf"](grid, c))
        ax.plot(grid, pdf * (wv if k == 0 else 1 - wv), lw=2,
                label=f"component {k+1} (weight {wv if k == 0 else 1-wv:.2f})")
    ax.set_xlabel("SNR (linear)"); ax.set_ylabel("density")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.tight_layout()
    if save_prefix:
        for ext in ("eps", "pdf", "png"):
            plt.savefig(f"{save_prefix}.{ext}", dpi=300, bbox_inches="tight")
    plt.show() if show else plt.close(fig)
    return fig


def plot_dispersion(fits, rssi, snr_db, r_center, data=None,
                    save_prefix="Dispersion", figsize=(10, 6.5),
                    r_agc=None, subsample=6000, show=True):
    import matplotlib.pyplot as plt
    rssi = np.asarray(rssi, float)
    snr_db = np.asarray(snr_db, float)
    grid = np.linspace(rssi.min() - 2, rssi.max() + 2, 400)
    fig, ax = plt.subplots(figsize=figsize)
    idx = np.random.default_rng(0).choice(len(rssi),
                                          size=min(subsample, len(rssi)), replace=False)
    ax.scatter(rssi[idx], snr_db[idx], s=8, alpha=0.3, color="0.5", label="Measurements")
    for name, (spec, params) in fits.items():
        ax.plot(grid, mean_db(spec, params, grid, r_center), lw=2.2,
                label=f"E[SNR|r] - {name}")
    if r_agc is not None:
        ax.axvline(r_agc, color="red", ls="--", lw=1.4, label=f"r_AGC={r_agc:.1f} dBm")
    ax.set_xlabel("RSSI (dBm)"); ax.set_ylabel("SNR (dB)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); plt.tight_layout()
    if save_prefix:
        for ext in ("eps", "pdf", "png"):
            plt.savefig(f"{save_prefix}.{ext}", dpi=300, bbox_inches="tight")
    plt.show() if show else plt.close(fig)
    return fig


def plot_widths(rows_by_model, save_prefix="Widths", show=True):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    first = next(iter(rows_by_model.values()))
    ax.plot([r["r0"] for r in first], [r["emp_iqr_detrended"] for r in first],
            "ko--", lw=2, label="Empirical (detrended)")
    for name, rows in rows_by_model.items():
        ax.plot([r["r0"] for r in rows], [r["mod_iqr"] for r in rows],
                "o-", lw=1.8, label=name)
    ax.set_xlabel("RSSI (dBm)"); ax.set_ylabel("Conditional IQR (dB)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); plt.tight_layout()
    if save_prefix:
        for ext in ("pdf", "png"):
            plt.savefig(f"{save_prefix}.{ext}", dpi=300, bbox_inches="tight")
    plt.show() if show else plt.close(fig)
    return fig


def plot_qr_coverage(cmp, save_prefix="QRcoverage", show=True):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(1, 6)
    for method, vals in cmp["coverage_by_quintile"].items():
        ax.plot(x, vals, "o-", label=method)
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set_xticks(x); ax.set_xlabel("RSSI quintile")
    ax.set_ylabel("coverage at tau = 0.5")
    ax.set_ylim(0, 1); ax.grid(alpha=0.3); ax.legend(fontsize=8); plt.tight_layout()
    if save_prefix:
        for ext in ("pdf", "png"):
            plt.savefig(f"{save_prefix}.{ext}", dpi=300, bbox_inches="tight")
    plt.show() if show else plt.close(fig)
    return fig


# =============================================================================
# 18. reporting
# =============================================================================
def fmt(v, nd=4):
    if v is None:
        return "--"
    if isinstance(v, str):
        return v
    if isinstance(v, (float, np.floating)):
        return "--" if not np.isfinite(v) else f"{v:.{nd}f}"
    return str(v)


def md_table(headers, rows, nd=4):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(fmt(v, nd) for v in r) + " |")
    return "\n".join(lines)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(obj), fh, indent=2)


def new_run_dir(root="results", tag=None):
    tag = tag or time.strftime("%Y-%m-%d_%H%M%S")
    path = os.path.join(root, tag)
    os.makedirs(os.path.join(path, "figs"), exist_ok=True)
    return path


def write_run_info(path, **meta):
    lines = [f"FinalEstLib {__version__}",
             f"source_hash {source_hash()}",
             f"timestamp {time.strftime('%Y-%m-%d %H:%M:%S')}"]
    try:
        import scipy
        lines.append(f"numpy {np.__version__}  scipy {scipy.__version__}")
    except Exception:
        pass
    lines += [f"{k} {v}" for k, v in meta.items()]
    with open(os.path.join(path, "run_info.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def reproduce_check(baseline_json, results, mapping, tol=1e-6):
    """Compare against an earlier run.  `mapping` is explicit: {old: new}."""
    with open(baseline_json) as fh:
        base = json.load(fh)["models"]
    bad = []
    for old, new in mapping.items():
        if old not in base or new not in results:
            continue
        for key in ("cond_obs", "marg_obs", "ks"):
            a, b = base[old].get(key), results[new].get(key)
            if a is None or b is None:
                continue
            if abs(a - b) > tol:
                bad.append(dict(baseline=old, new=new, key=key,
                                old_value=a, new_value=b, delta=b - a))
    return bad


# =============================================================================
# 19. self-test
# =============================================================================
if __name__ == "__main__":
    print(f"FinalEstLib {__version__} self-test")
    d = prepare_data(make_synthetic(n=2000, seed=1))

    for name in ("FD", "PC", "PC-Q", "H-GB2", "FD-GG"):
        r = fit_comp(spec_for(name), d["rssi"], d["snr"], r_center=d["r_center"],
                     n_runs=1, n_particles=20, max_iter=40, seed=0,
                     check_degeneracy=False)
        print(f"  {name:<9} k={r['k']:2d} nll_obs={r['nll_data']/d['N']:.4f}")

    r = fit_comp(spec_for("FD"), d["rssi"], d["snr"], r_center=d["r_center"],
                 method="EM", max_iter=30, seed=0)
    print(f"  EM        k={r['k']:2d} nll_obs={r['nll_data']/d['N']:.4f}")

    base = fit_comp(spec_for("PC"), d["rssi"], d["snr"], r_center=d["r_center"],
                    n_runs=1, n_particles=20, max_iter=40, seed=0,
                    check_degeneracy=False)
    prof = profile(spec_for("PC"), base["params"], d["rssi"], d["snr"],
                   d["r_center"], idx=4, values=[5, 10, 20])
    print("  profile ok:", prof[["value", "nll_obs"]].round(4).values.tolist())
    print("  done")
