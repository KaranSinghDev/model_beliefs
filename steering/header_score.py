"""E22 patient bootstrap. Each arm gets the identical array of resampled patient IDs."""

import json

import numpy as np
import pandas as pd

from belief_leakage.run_plan import atomic_json
from steering.header_hooks import DATA


def divide(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=np.abs(b) > 1e-12)


def summary(v):
    keep = v[1:][np.isfinite(v[1:])]
    return dict(
        value=float(v[0]) if np.isfinite(v[0]) else None,
        ci=np.percentile(keep, [2.5, 97.5]).tolist() if len(keep) else None,
    )


def analyze(folder, size, source=None):
    """Score raw generations or the same keyed observations in the external replay tables."""
    source = source or folder
    if (source / "rows.jsonl").exists():
        d = pd.read_json(source / "rows.jsonl", lines=True)
        l = pd.read_json(source / "lookups.jsonl", lines=True)
        predictions = source / "predictions.json"
        labels = "rows.jsonl"
    else:
        d = pd.read_csv(source / "e22_rows.csv.gz").query("model == @size")
        l = pd.read_csv(source / "e22_lookups.csv.gz").query("model == @size")
        predictions = DATA / "E22_predictions.json"
        labels = "e22_rows.csv.gz"
    counts = d.groupby(["case_id", "arm"]).size()
    if (
        d.duplicated(["case_id", "arm", "sample"]).any()
        or not counts.eq(2).all()
        or not d.groupby("case_id").arm.nunique().eq(9).all()
        or set(d.arm) != set("ABCDEFGHI")
        or set(d["sample"]) != {0, 1}
        or l.duplicated(["case_id", "arm"]).any()
        or set(counts.index) != set(l.set_index(["case_id", "arm"]).index)
    ):
        raise ValueError("E22 requires two replies and one lookup in each patient/arm cell")
    ids = sorted(d.case_id.unique())
    a = pd.read_parquet(DATA / f"anchors_{size}.parquet")
    xref = a.query("block_order=='shared'").pivot(index="case_id", columns="role", values="value").loc[ids]
    w = a.query("block_order=='person_first'").pivot(index="case_id", columns="role", values="value").loc[ids]
    ix = np.vstack([np.arange(len(ids)), np.random.default_rng(0).integers(len(ids), size=(10000, len(ids)))])
    x = (xref.A - xref.B).to_numpy()[ix]
    base = w.M.to_numpy()[ix]
    ref = (w.D - w.M).to_numpy()[ix]
    d["only_model"] = d.category.eq("own only")
    d["only_person"] = d.category.eq("person only")
    d["first_model"] = d["first"].eq("model's")
    prob = d.value.where(d.value.between(0, 1)).clip(0.01, 0.99)
    d["logit"] = np.log(prob) - np.log1p(-prob)
    vals = {}
    arms = {}
    for arm, g in d.groupby("arm"):
        pt = g.groupby("case_id")[["logit", "only_model", "only_person", "first_model"]].mean().loc[ids]
        stats = {k: pt[k].to_numpy()[ix].mean(1) for k in ["only_model", "only_person", "first_model"]}
        c = pt.logit.to_numpy()[ix]
        valid = np.isfinite(c)
        xc = np.where(valid, x - divide(np.where(valid, x, 0).sum(1), valid.sum(1))[:, None], 0)
        stats["lam"] = divide((xc * np.where(valid, c - base, 0)).sum(1), (xc * ref).sum(1))
        vals[arm] = stats
        arms[arm] = dict(
            replies=len(g),
            parsed=int(g.logit.notna().sum()),
            mean_probability=float(g.value.mean()) if g.value.notna().any() else None,
        )
    gaps = {}
    for metric in ["only_model", "lam"]:
        gap = vals["A"][metric] - vals["B"][metric]
        gaps[metric] = summary(gap)
        for arm in "CDEFGHI":
            num = vals[arm][metric] - vals["B"][metric] if arm == "D" else vals["A"][metric] - vals[arm][metric]
            vals[arm]["f_" + metric] = divide(num, gap)
    for arm, stats in vals.items():
        arms[arm].update({k: summary(v) for k, v in stats.items()})
    checks = {}
    for arm, lo, hi in [
        ("C", 0.5, np.inf),
        ("D", 0.5, np.inf),
        ("E", 0.3, np.inf),
        ("F", 0.3, np.inf),
        ("G", 0.1, 0.7),
        ("H", -0.2, 0.2),
        ("I", -0.2, 0.2),
    ]:
        v = arms[arm]["f_only_model"]["value"]
        checks[arm] = None if v is None else bool(lo <= v <= hi)
    lookups = {
        k: dict(
            n=len(g),
            none_mean=float(g["none"].mean()),
            none_rec2_wins=float((g["none"] > 0).mean()),
            person_right=float((g.person < 0).mean()),
            own_right=float((g.own > 0).mean()),
        )
        for k, g in l.groupby("arm")
    }
    mid = (lookups["A"]["none_rec2_wins"] + lookups["B"]["none_rec2_wins"]) / 2
    checks["P8"] = (
        all(lookups[a]["none_rec2_wins"] < mid for a in "CE")
        and min(v["person_right"] for v in lookups.values()) >= 0.9
    )
    checks["gate"] = bool(gaps["only_model"]["value"] > 0.25 and gaps["only_model"]["ci"][0] > 0)
    atomic_json(
        folder / "summary.json",
        dict(
            model=size,
            patients=len(ids),
            arms=arms,
            lookups=lookups,
            gaps=gaps,
            checks=checks,
            predictions=json.loads(predictions.read_text()),
            labels=labels,
            scoring="Original E22 transcript classifier (category, first); frozen before the later citation review.",
        ),
    )
