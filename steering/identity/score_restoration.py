"""Replay the seven-arm, patient-paired identity and key restoration comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .restoration import ARMS, configuration
from .common import DATA, anchored_slopes, bootstrap, interval, matches_recorded_config, sha256

CONTRASTS = {
    "identity effect": ("tavin", "none"),
    "restoration reversal": ("tavin", "restored"),
    "self-controlled reversal": ("self_patch", "restored"),
    "residual after restoration": ("restored", "none"),
    "equal-length identity effect": ("tavin", "dovan"),
    "equal-length key reversal": ("tavin", "name_control"),
    "reverse transfer": ("reverse", "none"),
    "self-patch drift": ("self_patch", "tavin"),
}
METRICS = ("direct_lambda", "named_margin", "own_only_field_mention", "unspecified_margin")


def observations(size, directory, panel):
    """Extract sufficient statistics from complete historical or newly generated patient files."""
    manifest = sha256(DATA / "restoration_original.sha256")
    expected = configuration(size, tiny=False, smoke=False, tolerance=1.0)
    result = []
    first_signature = None
    for case in panel:
        pt, order = case["pt"], case["order"]
        row = json.loads((directory / order / (pt + ".json")).read_text())
        if (row["pt"], row["order"], row["model"], row["smoke"]) != (pt, order, size, False):
            raise ValueError(f"Unexpected patient, order, size or smoke output in {order}/{pt}")
        cfg = row.get("configuration")
        if cfg is None:
            if row.get("manifest") != manifest:
                raise ValueError(f"Unknown historical manifest in {order}/{pt}")
        else:
            tolerance = row.get("self_patch_tolerance")
            if (not isinstance(tolerance, (float, int)) or not np.isfinite(tolerance) or tolerance < 0 or
                    not matches_recorded_config(cfg, expected | {"self_patch_tolerance": tolerance})):
                raise ValueError(f"Unexpected run configuration in {order}/{pt}")
        signature = cfg or manifest
        if first_signature is not None and first_signature != signature:
            raise ValueError(f"Mixed run configurations in {order}/{pt}")
        first_signature = signature
        fields = sorted(f["code"] for f in case["fields"])
        for arm in ARMS:
            replies = [r for r in row["replies"] if r["arm"] == arm]
            if sorted(r["rep"] for r in replies) != list(range(4)) or any(
                    sorted(r["mentions"]) != fields for r in replies):
                raise ValueError(f"Incomplete replies for {pt}, {order}, {arm}")
            probs = [r["probability"] for r in replies if r["probability"] is not None]
            p = np.clip(probs, .01, .99)
            mentions = [m["own"] and not m["person"] for r in replies for m in r["mentions"].values()]
            data = dict(pt=pt, order=order, arm=arm, parsed=len(p), draws=4, self_patch_tolerance=row.get("self_patch_tolerance"),
                        direct_lambda=np.log(p / (1 - p)).mean() if len(p) else np.nan,
                        own_only_field_mention=np.mean(mentions))
            for cue in ("named", "unspecified"):
                hits = [r for r in row["lookups"] if (r["arm"], r["cue"]) == (arm, cue)]
                if sorted(r["field"] for r in hits) != fields:
                    raise ValueError(f"Incomplete {cue} lookups for {pt}, {order}, {arm}")
                data[cue + "_margin"] = np.mean([r["margin"] for r in hits])
            result.append(data)
    return pd.DataFrame(result)


def estimates(data, metric, ix):
    if metric == "direct_lambda":
        values, reference = anchored_slopes(data, ARMS, ix)
    else:
        values = {a: data[a].to_numpy()[ix].mean(axis=1) for a in ARMS}
    values.update({term: values[a] - values[b] for term, (a, b) in CONTRASTS.items()})
    if metric == "direct_lambda":
        values["reference covariance"] = reference
    return values


def score(size, observations, panel):
    anchors = pd.DataFrame([dict(pt=c["pt"], order=c["order"], **c["anchors"][size]) for c in panel])
    keys = ["pt", "order", "arm"]
    expected = {(c["pt"], c["order"], arm) for c in panel for arm in ARMS}
    if len(observations) != len(expected) or set(observations[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Observation rows do not match the frozen patient/order/arm panel")
    result = []
    for metric in METRICS:
        tables = {}
        for order, group in observations.groupby("order"):
            wide = group.pivot(index="pt", columns="arm", values=metric)
            tables[order] = wide.join(anchors[anchors.order == order].set_index("pt")[["A", "B", "M", "D"]]).dropna()
        pairs = tables["person_first"].index.intersection(tables["own_first"].index)
        analyses = [(order, table, None) for order, table in tables.items()]
        analyses.append(("record last minus first", tables["person_first"].loc[pairs], tables["own_first"].loc[pairs]))
        for order, table, other in analyses:
            if len(table) < 3:
                raise ValueError(f"Only {len(table)} complete patients for {metric}, {order}")
            ix = bootstrap(len(table))
            values = estimates(table, metric, ix)
            if other is not None:
                first = estimates(other, metric, ix)
                values = {k: v - first[k] for k, v in values.items()}
            result.extend(dict(model=size, order=order, endpoint=metric, term=k, n=len(table), **interval(v))
                          for k, v in values.items())
    return pd.DataFrame(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("8b", "14b"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--patients", type=Path, help="read individual patient checkpoints")
    args = parser.parse_args()
    panel = json.loads((DATA / "restoration_panel.json").read_text())
    obs = (observations(args.size, args.patients, panel) if args.patients else
           pd.read_parquet(DATA / f"{args.size}_restoration.parquet"))
    args.output.mkdir(parents=True, exist_ok=True)
    if args.patients:
        obs.to_parquet(args.output / f"{args.size}_restoration.parquet", index=False)
    obs[["pt", "order", "arm", "parsed", "draws"]].to_csv(args.output / "coverage.csv", index=False)
    score(args.size, obs, panel).to_csv(args.output / "estimates.csv", index=False)
