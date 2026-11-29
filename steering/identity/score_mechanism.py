"""Patient bootstrap of identity interventions, using the 24 paired E22 lookup and writing margins."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from steering.header_hooks import DATA as HEADER_DATA
from .mechanism import configuration
from .common import DATA, bootstrap, interval, matches_recorded_config

STUDIES = ("patch", "blocking", "role")


def observations(directory, study, size, historical=False):
    rows = []
    ids = [c["pt"] for c in json.loads((HEADER_DATA / "e22_cases.json").read_text())[:24]]
    expected = configuration(study, size, tiny=False)
    first_signature = None
    for pt in ids:
        cell = json.loads((directory / (pt + ".json")).read_text())
        if cell["case_id"] != pt:
            raise ValueError(f"Wrong patient in {pt}.json")
        if not historical:
            cfg = cell["configuration"]
            if not matches_recorded_config(cfg, expected):
                raise ValueError(f"Unexpected configuration for {pt}")
            if first_signature is not None and cfg != first_signature:
                raise ValueError(f"Mixed run configurations for {pt}")
            first_signature = cfg

        def add(outcome, arm, value):
            rows.append(dict(pt=pt, protocol=study, outcome=outcome, arm=arm, value=value))
        for outcome, arms in cell["margins"].items():
            for arm, value in arms.items():
                if study == "patch":
                    for patch, margin in value.items():
                        add(outcome, arm if patch == "base" else arm + "/" + patch, margin)
                else:
                    add(outcome, arm, value)
        for arm, directions in cell.get("projection", {}).items():
            add("projection", arm, directions["d"]["mean"] if historical else directions)
    return pd.DataFrame(rows)


def score(size, obs):
    results = []
    panel = {c["pt"] for c in json.loads((HEADER_DATA / "e22_cases.json").read_text())[:24]}
    for (study, outcome), group in obs.groupby(["protocol", "outcome"]):
        table = group.pivot(index="pt", columns="arm", values="value").sort_index()
        if set(table.index) != panel or table.isna().any().any():
            raise ValueError(f"Incomplete {study} {outcome} panel")
        ix = bootstrap(len(table), seed=0)

        def emit(arm, metric, samples):
            results.append(dict(model=size, protocol=study, outcome=outcome, arm=arm, metric=metric, **interval(samples)))

        def averages(values):
            return values.to_numpy()[ix].mean(1)
        h0, h1 = table["H0"], table["H1:none" if study == "blocking" else "H1"]
        den = averages(h1 - h0)
        emit("H1 - H0", "difference", den)
        if study == "blocking":
            for k in (1, 3, 10):
                table[f"H1:rand{k}_mean"] = table[[f"H1:rand{k}_{i}" for i in range(3)]].mean(axis=1)
        for arm, x in table.items():
            emit(arm, "mean", averages(x))
            if outcome == "projection":
                emit(arm, "minus H0", averages(x - h0))
                continue
            emit(arm, "wins", (x.to_numpy()[ix] > 0).sum(1))
            with np.errstate(divide="ignore", invalid="ignore"):
                if study == "blocking" and arm.startswith("H1:"):
                    emit(arm, "share removed", averages(h1 - x) / den)
                if study == "role":
                    emit(arm, "share", averages(x - h0) / den)
                    if arm.endswith(":blind"):
                        clean = table[arm.split(":")[0]]
                        emit(arm, "share removed from role", averages(clean - x) / averages(clean - h0))
                if study == "patch" and "/" in arm:
                    target = arm.split("/")[0]
                    base = table[target]
                    ref = table[("H1" if target == "H0" else "Q1") if target.endswith("0")
                                else ("H0" if target == "H1" else "Q0")]
                    emit(arm, "share", averages(x - base) / averages(ref - base))
    return pd.DataFrame(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices=("8b", "14b"))
    p.add_argument("output", type=Path)
    p.add_argument("--patients", type=Path, help="complete generation root containing patch, blocking and role")
    a = p.parse_args()
    obs = pd.concat([observations(a.patients / k / a.size, k, a.size) for k in STUDIES]) if a.patients else pd.read_parquet(
        DATA / f"{a.size}_mechanism.parquet")
    a.output.mkdir(parents=True, exist_ok=True)
    score(a.size, obs).to_csv(a.output / "mechanism.csv", index=False)
