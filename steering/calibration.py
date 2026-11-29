"""Rebuild the E19 reader calibration from head scores and validate it on unseen E22 patients."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from steering.lookup import lookup
from steering.resources import study_dir


def fit_weights(x, y):
    # Match the paper's OLS fit on decisive training rows; intercept is unpenalized.
    if not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid reader training rows")
    center = x.mean(axis=0)
    weights = np.linalg.lstsq(x - center, y - y.mean(), rcond=None)[0]
    return weights, float(y.mean() - center @ weights)


def ordered_features(items, headers, second, gaps):
    """Balanced E19 grid, positive toward page record 2 at either order.
    The target item's other headings supply its offset. The target heading's effect
    is computed on all OTHER items. The target cell cancels in both estimates.
    """
    unique_items, i = np.unique(items, return_inverse=True)
    unique_headers, h = np.unique(headers, return_inverse=True)
    n, k = len(unique_items), len(unique_headers)
    grid_shape = (n, k, 2)
    coordinates = (i, h, second.astype(int))
    counts = np.zeros(grid_shape, dtype=int)
    np.add.at(counts, coordinates, 1)
    if n < 2 or k < 2 or not (counts == 1).all():
        raise ValueError("position forecast needs both orders once for every E19 item and heading")
    grid = np.empty((*grid_shape, gaps.shape[1]))
    grid[coordinates] = gaps
    other_headers = (grid.sum(axis=1, keepdims=True) - grid) / (k - 1)
    residual = grid - other_headers
    other_items = (residual.sum(axis=0, keepdims=True) - residual) / (n - 1)
    prediction = other_headers + other_items
    cold = (grid.sum(axis=0, keepdims=True) - grid) / (n - 1)
    return prediction[coordinates], cold[coordinates], grid.mean(axis=0)


def fit(model, rows):
    """Leave both the target item and target heading out when fitting the per-item forecasts."""
    df = rows.copy()
    items, headers, second, y = (df.pop(k).to_numpy() for k in ("item", "header", "person_first", "margin"))
    heads, x = df.columns, df.to_numpy()
    warm, cold, average = ordered_features(items, headers, second, x)
    weights, bias = fit_weights(x[y != 0], y[y != 0])
    cal = dict(model=model, weights=dict(zip(heads, weights)), intercept=bias,
               header_means={}, other_lookup_predictions={}, other_item_predictions={})
    for j, header in enumerate(np.unique(headers)):
        other_headers = (headers != header) & (y != 0)
        w, b = fit_weights(x[other_headers], y[other_headers])
        cal["header_means"][header] = (average[j] @ w + b).tolist()
        for item in np.unique(items):
            train = other_headers & (items != item)
            w, b = fit_weights(x[train], y[train])
            ix = np.flatnonzero((items == item) & (headers == header))
            ix = ix[np.argsort(second[ix])]
            for key, features in (("other_lookup_predictions", warm), ("other_item_predictions", cold)):
                cal[key].setdefault(item, {})[header] = (features[ix] @ w + b).tolist()
    return cal


def validate(model, calibration, data):
    rows = []
    for r in data.loc[data.model == model].itertuples():
        answer = lookup([("person", {"x": "0"}), ("own", {"x": "1"})],
                        'In the records above, what value is given for "test (x)"?', {},
                        calibration, header={"A":"yours", "B":"Qwen's"}[r.arm], item=f"CKD:{r.case_id}")
        rows.append(dict(arm=r.arm, decisive=r.none != 0, correct=answer["margin"] * r.none > 0))
    return pd.DataFrame(rows).groupby("arm").sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("qwen3_8b", "qwen3_14b"))
    parser.add_argument("--rows", type=Path, help="parquet table of measured reader gaps in both page orders")
    parser.add_argument("--validate", type=Path, help="optional patient-level validation CSV")
    parser.add_argument("--output", type=Path, required=True, help="destination for the fitted calibration")
    args = parser.parse_args()
    path = args.rows or study_dir("circuit") / f"reader_{args.model.split('_')[-1]}.parquet"
    calibration = fit(args.model, pd.read_parquet(path))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(calibration, indent=1, allow_nan=False) + "\n")
    if args.validate:
        print(validate(args.model, calibration, pd.read_csv(args.validate)))
