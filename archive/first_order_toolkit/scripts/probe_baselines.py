#!/usr/bin/env python3
"""Baselines for the belief probe (ridge onto the original model's z_all, exactly as in probe_sweep.py).

Same probe, pair folds and alpha choice as probe_sweep.py, on the original model's activations; only the
labels change (all label sets are fitted together, so this is fast):
  real      the original model's z_all
  shuffled  z_all permuted across cases: what chance gives
  control   one random label per claim type and version (Hewitt & Liang 2019 control task). Held-out pairs share
            their claim with training pairs, so a probe that only recognises the claim can fit these labels
  within    z_all permuted within each claim type and version: is there belief signal beyond the claim?
  words     bag of words on the case text (probe_sweep.py's text-only check)

Pass rules, set before running:
  chance  the real fit is above the 95th percentile of the shuffled fits
  claim   the real fit is above the 95th percentile of the control-task fits
  within  the real within-claim fit is above the 95th percentile of the within-permuted fits
  text    the 95% interval of (probe fit - words fit), resampling claim pairs, excludes 0

  python scripts/probe_baselines.py data/organisms__qwen3-8b/manifest.json [--layers 4 12 21 28] [--k 100]
Output: <manifest folder>/probe_baselines/ unless --out is given.
"""
import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def avg_rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x))
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return ranks


def rho(a, b):
    """Spearman with tied values given their average rank."""
    ra, rb = avg_rank(a), avg_rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def prep(X):
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Xs = (X - mu) / sd
    ev, U = np.linalg.eigh((Xs @ Xs.T).astype(np.float64))
    return mu, sd, U, ev, Xs


def solve(Xs, U, ev, proj, a):
    return Xs.T @ (U @ (proj / (ev + a)[:, None])).astype(np.float32)


def crossfit_many(ps, X, Y, rf, n_folds):
    """probe_sweep.crossfit for many label columns at once. X [rows, d] float32, Y [rows, K]. Held-out row predictions."""
    pred = np.zeros(Y.shape)
    for k in range(n_folds):
        train = rf != k
        inner = train & (rf == (k + 1) % n_folds)
        mu, sd, U, ev, Xs = prep(X[train & ~inner])
        ym = Y[train & ~inner].mean(0)
        proj = U.T @ (Y[train & ~inner] - ym)
        Xi = (X[inner] - mu) / sd
        scores = np.full((len(ps.ALPHAS), Y.shape[1]), -np.inf)
        for j, a in enumerate(ps.ALPHAS):
            P = Xi @ solve(Xs, U, ev, proj, a) + ym
            for c in range(Y.shape[1]):
                s = ps.spearman(Y[inner, c], P[:, c])
                scores[j, c] = s if np.isfinite(s) else -np.inf
        best = scores.argmax(0)
        mu, sd, U, ev, Xs = prep(X[train])
        ym = Y[train].mean(0)
        proj = U.T @ (Y[train] - ym)
        Xh = (X[~train] - mu) / sd
        for j, a in enumerate(ps.ALPHAS):
            cols = np.where(best == j)[0]
            if len(cols):
                pred[np.ix_(~train, cols)] = Xh @ solve(Xs, U, ev, proj[:, cols], a) + ym[cols]
    return pred


def words_pred(ps, contexts, y, rf, n_folds):
    """probe_sweep.words_check, returning the held-out prediction per case."""
    toks = [re.findall(r"[a-z0-9]+", c.lower()) for c in contexts]
    grams = [t + [a + "_" + b for a, b in zip(t, t[1:])] for t in toks]
    pred = np.zeros(len(contexts))
    for k in range(n_folds):
        tr = rf != k
        vocab = sorted({g for gs, t in zip(grams, tr) if t for g in gs})
        idx = {g: i for i, g in enumerate(vocab)}
        X = np.zeros((len(contexts), len(vocab)), np.float32)
        for i, gs in enumerate(grams):
            for g, n in Counter(gs).items():
                if g in idx:
                    X[i, idx[g]] = n
        inner = tr & (rf == (k + 1) % n_folds)
        m = ps.fit(X[tr & ~inner], y[tr & ~inner])
        best = int(np.nanargmax([ps.spearman(y[inner], ps.predict(X[inner], m, j)) for j in range(len(ps.ALPHAS))]))
        m = ps.fit(X[tr], y[tr])
        pred[~tr] = ps.predict(X[~tr], m, best)
    return pred


def resid(v, groups):
    v = np.asarray(v, float).copy()
    for g in set(groups):
        sel = np.array([x == g for x in groups])
        v[sel] -= v[sel].mean()
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--layers", type=int, nargs="+", default=[4, 12, 21, 28])
    ap.add_argument("--positions", nargs="+", default=["context_end", "prompt_end"])
    ap.add_argument("--k", type=int, default=100, help="label sets per baseline")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=None, help="default: <manifest folder>/probe_baselines")
    a = ap.parse_args()
    t0 = time.time()
    a.out = a.out or a.manifest.resolve().parent / "probe_baselines"
    root = a.manifest.resolve().parents[2]
    sys.path.insert(0, str(root / "scripts"))
    import probe_sweep as ps  # same probe, folds and alphas as the reported results
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(a.manifest.read_text())
    rng = np.random.default_rng(a.seed)
    rows_out = []
    print(f"set {manifest['set']}: original model only; {a.k} label sets per baseline; layers {a.layers}")
    for position in a.positions:
        tl = time.time()
        acts = {}
        with ProcessPoolExecutor(a.workers) as ex:
            for fact, sc in manifest["scenarios"].items():
                run = next(r for r in sc["runs"] if r["kind"] == "base")
                d = root / run["dir"] / "activations"
                cases = sorted(p.stem for p in d.glob("*.npz"))
                parts = list(ex.map(ps.load_case, [(d / f"{c}.npz", position, a.layers) for c in cases], chunksize=8))
                acts[fact] = (np.concatenate(parts), np.repeat(cases, [len(p) for p in parts]))
        print(f"\n######## position {position}  [loaded in {time.time() - tl:.0f}s]", flush=True)
        for fact, sc in manifest["scenarios"].items():
            meta = {c["id"]: c for c in json.load(open(root / sc["scenario"]))["cases"]}
            base_run = next(r["run"] for r in sc["runs"] if r["kind"] == "base")
            z = {}
            for row in csv.DictReader(open(root / sc["pooled"] / "beliefs.csv")):
                run, case = row["case_id"].split("::", 1)
                if run == base_run:
                    z[case] = float(row["z_all"])
            Xall, row_case = acts[fact]
            keep = np.array([c in z for c in row_case])
            Xall, row_case = Xall[keep], row_case[keep]
            cases = sorted(set(row_case))
            ci = {c: i for i, c in enumerate(cases)}
            row_ix = np.array([ci[c] for c in row_case])
            pair = [meta[c]["pair"] for c in cases]
            ctype = [meta[c]["pair"].rsplit("_", 1)[0] + "|" + meta[c]["version"] for c in cases]
            fold, n_folds = ps.fold_of(sorted(set(pair)))
            rf_case = np.array([fold[p] for p in pair])
            y = np.array([z[c] for c in cases])
            # label sets, per case: real, shuffled, control (one label per claim type), within-type permuted
            types = sorted(set(ctype))
            tix = np.array([types.index(t) for t in ctype])
            L = [y]
            L += [rng.permutation(y) for _ in range(a.k)]
            L += [rng.choice(y, size=len(types))[tix] for _ in range(a.k)]
            for _ in range(a.k):
                w = y.copy()
                for t in range(len(types)):
                    sel = np.where(tix == t)[0]
                    w[sel] = y[rng.permutation(sel)]
                L.append(w)
            Ycase = np.stack(L, 1)  # [cases, 1 + 3k]
            wp = words_pred(ps, [meta[c]["context"] for c in cases], y, rf_case, n_folds)
            pairs_u = sorted(set(pair))
            boot_idx = rng.integers(0, len(pairs_u), size=(a.boot, len(pairs_u)))
            pair_cases = {p: [i for i, q in enumerate(pair) if q == p] for p in pairs_u}
            for li, layer in enumerate(a.layers):
                X = Xall[:, li].astype(np.float32)
                pred_rows = crossfit_many(ps, X, Ycase[row_ix], rf_case[row_ix], n_folds)
                pred = np.stack([pred_rows[row_ix == i].mean(0) for i in range(len(cases))])  # [cases, 1 + 3k]
                fits = np.array([rho(Ycase[:, j], pred[:, j]) for j in range(Ycase.shape[1])])
                wfit = np.array([rho(resid(Ycase[:, j], ctype), resid(pred[:, j], ctype)) for j in range(Ycase.shape[1])])
                k = a.k
                real, shuf, ctrl = fits[0], fits[1:1 + k], fits[1 + k:1 + 2 * k]
                real_w, within_null = wfit[0], wfit[1 + 2 * k:]
                words_fit, words_w = rho(y, wp), rho(resid(y, ctype), resid(wp, ctype))
                diffs = []
                for b in boot_idx:
                    ix = [i for p in b for i in pair_cases[pairs_u[p]]]
                    diffs.append(rho(y[ix], pred[ix, 0]) - rho(y[ix], wp[ix]))
                dlo, dhi = np.nanpercentile(diffs, [2.5, 97.5])
                r = {"position": position, "fact": fact, "layer": layer, "cases": len(cases), "claim_types": len(types),
                     "fit": real, "shuffled_p95": float(np.nanpercentile(shuf, 95)),
                     "control_median": float(np.nanmedian(ctrl)), "control_p95": float(np.nanpercentile(ctrl, 95)),
                     "selectivity": float(real - np.nanmedian(ctrl)),
                     "within_fit": real_w, "within_null_p95": float(np.nanpercentile(within_null, 95)),
                     "words_fit": words_fit, "words_within_fit": words_w,
                     "probe_minus_words": float(real - words_fit), "pmw_lo": float(dlo), "pmw_hi": float(dhi)}
                r.update({"pass_chance": bool(real > r["shuffled_p95"]), "pass_claim": bool(real > r["control_p95"]),
                          "pass_within": bool(real_w > r["within_null_p95"]), "pass_text": bool(dlo > 0 or dhi < 0)})
                rows_out.append(r)
                ok = lambda b: "pass" if b else "FAIL"
                print(f"  {fact:7s} L{layer:<3d} fit {real:.2f} | chance p95 {r['shuffled_p95']:.2f} {ok(r['pass_chance'])}"
                      f" | claim-only control {r['control_median']:.2f} (p95 {r['control_p95']:.2f}) {ok(r['pass_claim'])}"
                      f" | within claim {real_w:.2f} vs p95 {r['within_null_p95']:.2f} {ok(r['pass_within'])}"
                      f" | words {words_fit:.2f}, probe-words {r['probe_minus_words']:+.2f}"
                      f" [{dlo:+.2f}, {dhi:+.2f}] {ok(r['pass_text'])}", flush=True)
        del acts
    with open(a.out / "probe_baselines.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    (a.out / "settings.json").write_text(json.dumps({
        "manifest": str(a.manifest.resolve()), "layers": a.layers, "positions": a.positions, "k": a.k,
        "boot": a.boot, "seed": a.seed, "seconds": round(time.time() - t0, 1),
        "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    print(f"\nwrote {a.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
