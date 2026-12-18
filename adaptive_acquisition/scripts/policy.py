"""Acquisition / stopping policy (protocol §3-§6). Inference uses ONLY acquired images and label-free model outputs.

Model outputs are precomputed by label-free estimators trained on training specimens; they are looked up by the
SHA-1 of the image bytes returned by the official `Replay.request`, so a policy can only obtain outputs for views
it has actually acquired (and paid for).
"""
import hashlib
import numpy as np, pandas as pd
from aa_common import *
from reliable_sem.core import Replay

FEATS = ["dis", "ent", "tta", "het_unet", "con", "noi", "v_bse_high", "v_se_low", "v_se_high"]


def add_features(d):
    d = d.copy()
    d["dis"] = 100 * (d.f_unet - d.f_rf).abs()
    for v in ("bse_high", "se_low", "se_high"):
        d[f"v_{v}"] = (d.view == v).astype(float)
    return d


class ErrorModel:
    """kind: 'R' ridge on F1-F5 + view (alpha 10), 'U' OLS on entropy, 'D' disagreement (no fit)."""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, inner):
        if self.kind == "D":
            return self
        d = add_features(inner); y = 100 * (d.f_unet - d.ref).abs().values  # training-specimen labels only
        cols = FEATS if self.kind == "R" else ["ent"]
        X = d[cols].values.astype(float)
        self.mu, self.sd = X.mean(0), np.maximum(X.std(0), 1e-9)
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        lam = 10.0 if self.kind == "R" else 0.0
        P = np.diag([0.0] + [lam] * len(cols))
        self.coef = np.linalg.solve(Z.T @ Z + P + 1e-9 * np.eye(Z.shape[1]), Z.T @ y)
        self.cols = cols
        return self

    def predict(self, feat_row):
        if self.kind == "D":
            return float(feat_row["dis"])
        x = (np.array([feat_row[c] for c in self.cols], float) - self.mu) / self.sd
        return max(0.0, float(np.r_[1.0, x] @ self.coef))


class LabelFreeOracleCache:
    """Maps image bytes -> label-free feature record (no reference column is stored)."""

    def __init__(self, outer_records, roi_set):
        d = add_features(outer_records)
        self.by_hash = {}
        for _, r in d[d.roi.isin(roi_set)].iterrows():
            h = hashlib.sha1(np.ascontiguousarray(image(r["roi"], r["view"])).tobytes()).hexdigest()
            rec = {k: r[k] for k in FEATS + ["f_unet", "f_rf", "view"]}
            self.by_hash[h] = rec

    def __call__(self, observation):
        return self.by_hash[hashlib.sha1(np.ascontiguousarray(observation.image).tobytes()).hexdigest()]


def run_sequential(region, model, cache, cap_extra_he, tol=TOL_PP, order=EXTRA):
    """Returns dict with acquired views, final view, predicted error, decision, cost."""
    budget = view_cost(region, "bse_low") + cap_extra_he * HE + 1e-6
    rp = Replay(region, image, budget=budget)
    obs = {"bse_low": cache(rp.request("bse_low"))}
    trace = []
    while True:
        ehat = {v: model.predict(o) for v, o in obs.items()}
        vstar = min(ehat, key=ehat.get)
        trace.append(f"{'+'.join(obs)}:e={ehat[vstar]:.1f}")
        if ehat[vstar] <= tol:
            decision = "accept"; break
        nxt = [v for v in order if v not in obs and rp.cost + view_cost(region, v) <= budget]
        if not nxt:
            decision = "flag_unresolved"; break
        obs[nxt[0]] = cache(rp.request(nxt[0]))
    return dict(acquired=tuple(obs), final_view=vstar, ehat=ehat[vstar], ehat_all=ehat,
                f=float(obs[vstar]["f_unet"]), decision=decision, accepted=decision == "accept",
                cost_he=rp.cost / HE, trace=" > ".join(trace))


def final_from_set(region, acquired, model, cache_rows, tol=TOL_PP):
    """Argmin-ê final estimate for a given acquisition set (used by matched-random controls)."""
    ehat = {v: model.predict(cache_rows[v]) for v in acquired}
    v = min(ehat, key=ehat.get)
    return v, ehat[v], ehat[v] <= tol
