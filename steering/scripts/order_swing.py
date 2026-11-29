"""Replay the Study 2 paired order slopes with the published patient bootstrap."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from belief_leakage import binding, binding_analysis as ba, leakage


def score(beliefs):
    rng = np.random.default_rng(5)
    rows = []
    # The published intervals share one random stream across these panels in order.
    for model in ("8b", "14b"):
        for method in ("direct", "latent"):
            group = beliefs[(beliefs.model == model) & (beliefs.method == method)]
            for arm in ("false_verified", "partial_original", "false_labelled", "partial_labelled"):
                panel = group[group.arm == arm]
                if panel.empty:
                    continue
                wide = ba.wide_frame(panel)
                columns = {c for order in binding.ORDERS
                           for c in leakage.needed_columns(ba.roles_for(arm, order), wide)}
                wide = wide[sorted(columns)].dropna()

                def evaluate(sample):
                    return {arm: {"swing": ba.within_patient_swing(sample, arm)}}

                points, draws = leakage.bootstrap_draws(wide, evaluate, 2000, rng)
                lo, hi = leakage.interval(draws[arm]["swing"])
                rows.append(dict(model=model, method=method, arm=arm, patients=len(wide),
                                 estimate=points[arm]["swing"], lo=lo, hi=hi))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("beliefs", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    table = score(pd.read_parquet(args.beliefs))
    if args.out:
        table.to_csv(args.out, index=False)
    else:
        print(table.to_string(index=False))
