"""Replay the archived E22 citation review, same-field use labels and no-owner lookups."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from belief_leakage.leakage import interval

KEY = ["model", "case_id", "arm", "sample"]


def patient_outcomes(folder):
    replies = pd.read_csv(folder / "e22_rows.csv.gz")
    audit = pd.read_csv(folder / "e22_overrides.csv")
    data = replies.merge(audit, on=KEY, how="outer", validate="one_to_one", indicator=True)
    if (data._merge == "right_only").any() or (data.original.notna() & data.category.ne(data.original)).any():
        raise ValueError("Citation overrides do not match the archived replies")
    data["only_own"] = data.screened_label.fillna(data.category).eq("own only")
    labels = pd.read_csv(folder / "e22_fields.csv.gz")
    labels = labels[labels.queried].copy()
    labels["used_own"] = labels.adoption_review.eq("own")
    data = data.merge(labels[KEY + ["used_own"]], on=KEY, how="outer", validate="one_to_one")
    if data[["only_own", "used_own"]].isna().any().any():
        raise ValueError("Expected one same-field use judgment per reply")

    index = KEY[:-1]
    lookups = pd.read_csv(folder / "e22_lookups.csv.gz").set_index(index, verify_integrity=True)
    data = data.groupby(index)[["only_own", "used_own"]].mean().join(
        lookups["none"].gt(0).rename("lookup_win"), how="outer")
    if data.isna().any().any():
        raise ValueError("Lookup and reply panels differ")
    return data


def contrasts(data, draws=50000, seed=0):
    """Use the same resampled patients in all arms. The citation gap is A minus B."""
    records = []
    for model, panel in data.groupby(level="model"):
        cells = panel.droplevel("model").unstack("arm").sort_index()
        if cells.isna().any().any():
            raise ValueError(f"Incomplete patient panel for {model}")
        n = len(cells)
        samples = np.random.default_rng(seed).integers(n, size=(draws, n))
        for metric in panel:
            means = {}
            for arm, values in cells[metric].items():
                array = values.to_numpy(dtype=float)
                means[arm] = np.r_[array.mean(), array[samples].mean(axis=1)]
            for arm, values in means.items():
                gap = means["A"] - means["B"]
                difference = values - means["B"] if arm == "D" else means["A"] - values
                share = np.divide(difference, gap, where=gap != 0, out=np.full_like(gap, np.nan))
                for term, result in [("level", values), ("difference", difference), ("share", share)]:
                    lo, hi = interval(result[1:])
                    records.append(dict(model=model, arm=arm, metric=metric, term=term,
                                        patients=n, estimate=result[0], lo=lo, hi=hi))
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory with the four keyed E22 review tables")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    table = contrasts(patient_outcomes(args.folder))
    if args.out:
        table.to_csv(args.out, index=False)
    else:
        print(table.to_string(index=False))
