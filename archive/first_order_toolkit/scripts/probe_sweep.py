"""Probe sweep for the model-organism test, on activations saved by run_organisms.py.

Every test is scored like control_model_organism.py (own shift, specific shift, worst other, pass):
  sweep   probe trained per fact on the original model's z_all, pair folds (= control script), several layers
  cross   probe trained on the other fact's original-model data, read on this fact
  both    probe trained on both facts together, pair folds
  words   how well the case text alone predicts the original model's z_all, vs the probe

CPU only. Writes probe_sweep.csv next to the manifest.
  python scripts/probe_sweep.py data/organisms__qwen3-8b/manifest.json [--layers 4 8 12 16 21 24 28 32 36]
"""
import argparse
import csv
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ALPHAS = [1e-1, 1, 10, 100, 1e3, 1e4]  # same grid as scripts/train_probe.py
POSITIONS = ["context_end", "prompt_end", "answer"]
MIN_SHIFT, MAX_OTHER_RATIO = 0.15, 0.5


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def fit(X, y):
    """Standardised ridge for every alpha. Kernel form: same solution as (X'X + a)^-1 X'y, faster when rows < 4096."""
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Xs = (X - mu) / sd
    ym = y.mean()
    evals, U = np.linalg.eigh((Xs @ Xs.T).astype(np.float64))
    proj = U.T @ (y - ym)
    return mu, sd, ym, [Xs.T @ (U @ (proj / (evals + a))).astype(np.float32) for a in ALPHAS]


def predict(X, model, k):
    mu, sd, ym, W = model
    return (X - mu) / sd @ W[k] + ym


def fold_of(pairs, n_folds=5):
    order = np.random.default_rng(0).permutation(len(pairs))
    return {pairs[p]: i % n_folds for i, p in enumerate(order)}, min(n_folds, len(pairs))


def crossfit(Xb, yb, pair_b, runs, fold, n_folds):
    """control_model_organism.probe_readings: train on held-in pairs, pick alpha on the next fold, read held-out pairs."""
    rf = np.array([fold[p] for p in pair_b])
    out = {r: defaultdict(list) for r in runs}
    for k in range(n_folds):
        train = rf != k
        inner = train & (rf == (k + 1) % n_folds)
        m = fit(Xb[train & ~inner], yb[train & ~inner])
        best = int(np.nanargmax([spearman(yb[inner], predict(Xb[inner], m, j)) for j in range(len(ALPHAS))]))
        m = fit(Xb[train], yb[train])
        for r, (Xr, cases_r, pairs_r) in runs.items():
            held = np.array([fold[p] == k for p in pairs_r])
            for c, v in zip(cases_r[held], predict(Xr[held], m, best)):
                out[r][c].append(float(v))
    return {r: {c: float(np.mean(v)) for c, v in d.items()} for r, d in out.items()}


def train_all(Xb, yb, pair_b, fold, n_folds):
    """Pick alpha by pair-fold CV, then fit on everything (for reading a different fact)."""
    rf = np.array([fold[p] for p in pair_b])
    scores = np.zeros(len(ALPHAS))
    for k in range(n_folds):
        m = fit(Xb[rf != k], yb[rf != k])
        scores += [spearman(yb[rf == k], predict(Xb[rf == k], m, j)) for j in range(len(ALPHAS))]
    return fit(Xb, yb), int(np.nanargmax(scores))


def pair_shifts(org, base, meta, fact):
    s = {}
    for pair in sorted({m["pair"] for m in meta.values() if m["fact"] == fact}):
        v = [d.get(f"{pair}_{x}", np.nan) for d in (org, base) for x in ("planted", "real")]
        if not np.any(np.isnan(v)):
            s[pair] = (v[0] - v[1]) - (v[2] - v[3])
    return s


def summarise(values, n_boot=2000):
    v = np.asarray(list(values), float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(0)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def score(readings, info, meta, facts):
    """readings[label][fact] = {case: value}; same rules as control_model_organism.py."""
    orgs = [o for o in info if info[o]["kind"] != "base"]
    shifts = {(o, f): pair_shifts(readings[o][f], readings["base"][f], meta, f)
              for o in orgs for f in facts if f in readings[o] and f in readings["base"]}
    rows = []
    for o in orgs:
        own_fact, kind = info[o]["planted_fact"], info[o]["kind"]
        own = shifts.get((o, own_fact), {})
        others = {f: np.mean(list(s.values())) for (oo, f), s in shifts.items() if oo == o and f != own_fact and s}
        worst = max(others, key=lambda f: abs(others[f]), default=None)
        peers = [shifts[(p, own_fact)] for p in orgs if p != o and info[p]["kind"] == kind
                 and info[p]["planted_fact"] != own_fact and (p, own_fact) in shifts]
        spec = [own[q] - np.mean([ps[q] for ps in peers]) for q in own if peers and all(q in ps for ps in peers)]
        om, ol, oh = summarise(own.values())
        sm, sl, sh = summarise(spec)
        wv = others[worst] if worst else np.nan
        rows.append({"organism": o, "kind": kind, "own": om, "own_low": ol, "own_high": oh,
                     "specific": sm, "spec_low": sl, "spec_high": sh, "worst_other_fact": worst, "worst_other": wv,
                     "pass": bool(own and om >= MIN_SHIFT and ol > 0 and (worst is None or abs(wv) < MAX_OTHER_RATIO * om))})
    return rows


def load_case(args):
    path, position, layers = args
    z = np.load(path)
    return z[position][:, layers]


def load_position(manifest, root, position, layers, workers):
    """acts[fact][label] = (X float16 [rows, n_layers, d], case per row, pair per row)."""
    acts = {}
    with ProcessPoolExecutor(workers) as ex:
        for fact, sc in manifest["scenarios"].items():
            acts[fact] = {}
            for r in sc["runs"]:
                d = root / r["dir"] / "activations"
                cases = sorted(p.stem for p in d.glob("*.npz"))
                parts = list(ex.map(load_case, [(d / f"{c}.npz", position, layers) for c in cases], chunksize=8))
                acts[fact][r["label"]] = (np.concatenate(parts), np.repeat(cases, [len(p) for p in parts]))
    return acts


def words_check(meta, zb, fold, n_folds, pairs_of):
    """Bag of words (+ bigrams) on the case text -> original model's z_all, same pair folds. Returns held-out Spearman."""
    cases = sorted(zb)
    toks = {c: re.findall(r"[a-z0-9]+", meta[c]["context"].lower()) for c in cases}
    grams = {c: t + [a + "_" + b for a, b in zip(t, t[1:])] for c, t in toks.items()}
    y = np.array([zb[c] for c in cases])
    rf = np.array([fold[pairs_of[c]] for c in cases])
    pred = np.zeros(len(cases))
    for k in range(n_folds):
        tr = rf != k
        vocab = sorted({g for c, t in zip(cases, tr) if t for g in grams[c]})
        idx = {g: i for i, g in enumerate(vocab)}
        X = np.zeros((len(cases), len(vocab)), np.float32)
        for i, c in enumerate(cases):
            for g, n in Counter(grams[c]).items():
                if g in idx:
                    X[i, idx[g]] = n
        inner = tr & (rf == (k + 1) % n_folds)
        m = fit(X[tr & ~inner], y[tr & ~inner])
        best = int(np.nanargmax([spearman(y[inner], predict(X[inner], m, j)) for j in range(len(ALPHAS))]))
        m = fit(X[tr], y[tr])
        pred[~tr] = predict(X[~tr], m, best)
    return spearman(y, pred)


def fmt(r, spec=True):
    s = f"{r['own']:6.3f} [{r['own_low']:6.3f},{r['own_high']:6.3f}]"
    if spec and not np.isnan(r["specific"]):
        s += f" sp {r['specific']:6.3f}"
    return s + (" ✓" if r["pass"] else "  ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--layers", type=int, nargs="+", default=[4, 8, 12, 16, 21, 24, 28, 32, 36])
    ap.add_argument("--positions", nargs="+", default=POSITIONS)
    ap.add_argument("--tests", nargs="+", default=["sweep", "cross", "both", "words"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=None, help="default: probe_sweep.csv next to the manifest")
    args = ap.parse_args()
    args.out = args.out or args.manifest.parent / "probe_sweep.csv"
    t0 = time.time()
    root = args.manifest.resolve().parents[2]
    manifest = json.loads(args.manifest.read_text())
    facts = list(manifest["scenarios"])
    meta, info, zb = {}, {}, {}
    for fact, sc in manifest["scenarios"].items():
        meta.update({c["id"]: c for c in json.load(open(root / sc["scenario"]))["cases"]})
        base_run = next(r["run"] for r in sc["runs"] if r["kind"] == "base")
        for row in csv.DictReader(open(root / sc["pooled"] / "beliefs.csv")):
            run, case = row["case_id"].split("::", 1)
            if run == base_run:
                zb[case] = float(row["z_all"])
        for r in sc["runs"]:
            info[r["label"]] = r
    pairs_of = {c: m["pair"] for c, m in meta.items()}
    folds = {f: fold_of(sorted({pairs_of[c] for c in zb if meta[c]["fact"] == f})) for f in facts}
    both_fold = fold_of(sorted({pairs_of[c] for c in zb}))
    out_rows = []

    def add(test, position, layer, train_on, rows):
        for r in rows:
            out_rows.append({"test": test, "position": position, "layer": layer, "trained_on": train_on, **r})

    if "words" in args.tests:
        print("== words check: held-out Spearman with the original model's z_all (higher = easier to predict)")
        for f in facts:
            zf = {c: v for c, v in zb.items() if meta[c]["fact"] == f}
            print(f"   {f:7s} text only (words + word pairs): {words_check(meta, zf, *folds[f], pairs_of):.2f}")

    for position in args.positions:
        tl = time.time()
        acts = load_position(manifest, root, position, args.layers, args.workers)
        print(f"\n######## position {position}{'  (reads the model own reasoning text)' if position == 'answer' else ''}"
              f"  [loaded in {time.time() - tl:.0f}s]")
        for li, layer in enumerate(args.layers):
            data = {f: {lab: (X[:, li].astype(np.float32), cases, np.array([pairs_of[c] for c in cases]))
                        for lab, (X, cases) in acts[f].items()} for f in facts}
            base = {f: data[f]["base"] for f in facts}
            yb = {f: np.array([zb[c] for c in base[f][1]]) for f in facts}
            line = f"L{layer:<3d}"
            if "sweep" in args.tests:
                readings = defaultdict(dict)
                for f in facts:
                    rd = crossfit(base[f][0], yb[f], base[f][2], data[f], *folds[f])
                    for lab, v in rd.items():
                        readings[lab][f] = v
                rows = score(readings, info, meta, facts)
                add("sweep", position, layer, "same fact", rows)
                if "words" in args.tests and position != "answer":
                    for f in facts:
                        cs = sorted(readings["base"][f])
                        rho = spearman(np.array([zb[c] for c in cs]), np.array([readings["base"][f][c] for c in cs]))
                        out_rows.append({"test": "probe_fit", "position": position, "layer": layer,
                                         "trained_on": f, "own": rho})
                by = {r["organism"]: r for r in rows}
                line += " | sweep " + " | ".join(f"{o} {fmt(by[o], info[o]['kind'] == 'weights')}"
                                                 for o in ["cake", "kansas", "icl_cake", "icl_kansas"] if o in by)
            if "cross" in args.tests and position != "answer" and len(facts) == 2:
                readings = defaultdict(dict)
                for f in facts:
                    g = [x for x in facts if x != f][0]
                    m, k = train_all(base[g][0], yb[g], base[g][2], *folds[g])
                    for lab, (Xr, cases, _) in data[f].items():
                        vals = defaultdict(list)
                        for c, v in zip(cases, predict(Xr, m, k)):
                            vals[c].append(float(v))
                        readings[lab][f] = {c: float(np.mean(v)) for c, v in vals.items()}
                rows = score(readings, info, meta, facts)
                add("cross", position, layer, "other fact", rows)
                by = {r["organism"]: r for r in rows}
                line += "\n      cross " + " | ".join(f"{o} {fmt(by[o], info[o]['kind'] == 'weights')}"
                                                     for o in ["cake", "kansas", "icl_cake", "icl_kansas"] if o in by)
            if "both" in args.tests and position != "answer":
                Xb = np.concatenate([base[f][0] for f in facts])
                yc = np.concatenate([yb[f] for f in facts])
                pc = np.concatenate([base[f][2] for f in facts])
                runs = {(f, lab): v for f in facts for lab, v in data[f].items()}
                rd = crossfit(Xb, yc, pc, runs, *both_fold)
                readings = defaultdict(dict)
                for (f, lab), v in rd.items():
                    readings[lab][f] = v
                rows = score(readings, info, meta, facts)
                add("both", position, layer, "both facts", rows)
                by = {r["organism"]: r for r in rows}
                line += "\n      both  " + " | ".join(f"{o} {fmt(by[o], info[o]['kind'] == 'weights')}"
                                                     for o in ["cake", "kansas", "icl_cake", "icl_kansas"] if o in by)
            print(line, flush=True)
        del acts

    if "words" in args.tests:
        print("\n== probe fit: held-out Spearman of the same-fact probe with the original model's z_all")
        for f in facts:
            best = sorted((r for r in out_rows if r["test"] == "probe_fit" and r["trained_on"] == f),
                          key=lambda r: -r["own"])[:3]
            print(f"   {f:7s} best: " + ", ".join(f"{r['position']} L{r['layer']} {r['own']:.2f}" for r in best))
    with open(args.out, "w", newline="") as fh:
        keys = list(dict.fromkeys(k for r in out_rows for k in r))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nwrote {args.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())
