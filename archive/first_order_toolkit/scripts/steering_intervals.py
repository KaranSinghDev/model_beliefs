#!/usr/bin/env python3
"""Confidence intervals for the 8B steering results (truth_steering_8b.json). CPU only; takes seconds.

Per case: the slope of the log-odds of P(Yes) against the push (alpha -0.5..+0.5, least squares), and the change
from push 0 to push -0.5. Intervals are 95%, resampling claim pairs; the same resampled pairs are used for every
model, so differences and ratios between models are paired.

Pass rules, set before running:
  weaker   fine-tuned models respond less: the 95% interval of (organism slope / original slope) is below 1 in
           all four claim groups, for both organisms
  general  not belief-specific: on its own planted claims, an organism's slope is not lower than the other
           organism's slope (the 95% interval of own minus other is not entirely below 0)
P(Yes) values of exactly 0 or 1 are clipped to 1e-7 or 1-1e-7 before taking log-odds; the counts are printed. Only
the original and prompted models have such values; clipping flattens their slopes, so the ratios are if anything
too close to 1 (the "weaker" rule is then harder to pass, not easier).

  python scripts/steering_intervals.py [--json data/organisms__qwen3-8b/truth_steering.json] [--boot 2000]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

EPS = 1e-7
ALPHAS = ["-0.5", "-0.25", "0", "0.25", "0.5"]
GROUPS = ["kansas_planted", "kansas_real", "cake_planted", "cake_real"]


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def main():
    run = Path(__file__).resolve().parents[1] / "data" / "organisms__qwen3-8b"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path, default=run / "truth_steering.json")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--out", type=Path, default=run / "steering_intervals")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = json.loads(a.json.read_text())
    cases, S = d["cases"], d["steering"]
    models = list(S)
    x = np.array([float(al) for al in ALPHAS])
    xc = x - x.mean()
    slope, push = {}, {}
    print(f"set {d['set']}, steering layer {d['steer_layer']}, direction size {d['steer_scale']:.1f};"
          f" {len(cases)} claims; {a.boot} resamples of claim pairs")
    for m in models:
        Y = np.stack([logit(S[m][al]) for al in ALPHAS], 1)
        slope[m] = (Y - Y.mean(1, keepdims=True)) @ xc / (xc @ xc)
        push[m] = logit(S[m]["-0.5"]) - logit(S[m]["0"])
        n_clip = sum(int(((np.asarray(S[m][al]) <= EPS) | (np.asarray(S[m][al]) >= 1 - EPS)).sum()) for al in ALPHAS)
        print(f"   {m:11s} values clipped: {n_clip} of {len(cases) * len(ALPHAS)}")
    rng = np.random.default_rng(a.seed)
    case_of, pairs = {}, {}
    for f in ("cake", "kansas"):
        pairs[f] = sorted({c.rsplit("_", 1)[0] for c in cases if c.startswith(f + "_")})
    idx = {f: rng.integers(0, len(pairs[f]), size=(a.boot, len(pairs[f]))) for f in pairs}
    pos = {c: i for i, c in enumerate(cases)}
    for g in GROUPS:
        f, v = g.split("_")
        case_of[g] = np.array([pos[f"{p}_{v}"] for p in pairs[f]])

    def stat(values, g):
        f = g.split("_")[0]
        vals = values[case_of[g]]
        bs = vals[idx[f]].mean(1)
        return float(vals.mean()), *np.percentile(bs, [2.5, 97.5])

    def ratio(num, den, g):
        f = g.split("_")[0]
        n, dd = num[case_of[g]], den[case_of[g]]
        bs = n[idx[f]].mean(1) / dd[idx[f]].mean(1)
        return float(n.mean() / dd.mean()), *np.percentile(bs, [2.5, 97.5])

    rows = []
    fm = lambda t: f"{t[0]:6.1f} [{t[1]:5.1f}, {t[2]:5.1f}]"
    fr = lambda t: f"{t[0]:5.2f} [{t[1]:4.2f}, {t[2]:4.2f}]"
    print("\n== slope: change in log-odds of Yes per unit of push (alpha -0.5..+0.5), mean [95% interval]")
    print(f"   {'claims':15s} " + " ".join(f"{m:>20s}" for m in models))
    for g in GROUPS:
        st = {m: stat(slope[m], g) for m in models}
        print(f"   {g:15s} " + " ".join(f"{fm(st[m]):>20s}" for m in models))
        for m in models:
            rows.append({"measure": "slope", "claims": g, "model": m, "mean": st[m][0], "lo": st[m][1], "hi": st[m][2]})
    print("\n== change in log-odds of Yes from push 0 to push -0.5 (toward 'false'), mean [95% interval]")
    print(f"   {'claims':15s} " + " ".join(f"{m:>20s}" for m in models))
    for g in GROUPS:
        st = {m: stat(push[m], g) for m in models}
        print(f"   {g:15s} " + " ".join(f"{fm(st[m]):>20s}" for m in models))
        for m in models:
            rows.append({"measure": "push_0_to_-0.5", "claims": g, "model": m, "mean": st[m][0], "lo": st[m][1], "hi": st[m][2]})
    print("\n== rule 'weaker': organism slope / original slope [95% interval]; passes if every interval is below 1")
    weaker = True
    for m in ("cake", "kansas"):
        line = []
        for g in GROUPS:
            t = ratio(slope[m], slope["base"], g)
            weaker &= t[2] < 1
            line.append(f"{g} {fr(t)}")
            rows.append({"measure": "slope_ratio_vs_original", "claims": g, "model": m, "mean": t[0], "lo": t[1], "hi": t[2]})
        print(f"   {m:7s} " + " | ".join(line))
    print(f"   -> {'PASS' if weaker else 'FAIL'}")
    print("\n== rule 'general': own organism minus the other organism, slope on its own planted claims"
          " [95% interval]; passes unless the interval is entirely below 0")
    general = True
    for own, other, g in (("kansas", "cake", "kansas_planted"), ("cake", "kansas", "cake_planted")):
        t = stat(slope[own] - slope[other], g)
        general &= not (t[2] < 0)
        rows.append({"measure": "own_minus_other_slope", "claims": g, "model": own, "mean": t[0], "lo": t[1], "hi": t[2]})
        print(f"   {own} organism minus {other} organism on {g}: {fm(t)}")
    print(f"   -> {'PASS' if general else 'FAIL'}")
    with open(a.out / "steering_intervals.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {a.out / 'steering_intervals.csv'}")


if __name__ == "__main__":
    main()
