#!/usr/bin/env python3
"""Can a probe that only recognises claims produce the belief probe's results on the other models?

The belief probe (ridge onto the original model's z_all; same folds and alphas as probe_sweep.py) is trained on
the original model and read on every model's held-out claim pairs. Its shift on a model = (planted - real) on
that model minus the same on the original model (as in probe_sweep.py). The same is done for probes trained on
claim-only labels:
  random   one random label per claim and version (as in probe_baselines.py); shifts in label-SD units
  swapped  the real labels moved to another claim (same values; claims permuted within the fact, keeping the
           version and the case number), so the planted-vs-real pattern stays but the claim content does not

Pass rule, set before running: a model's probe shift counts as reading the belief only if it is beyond the 95th
percentile of the |random| shifts (in SD units) AND above the 95th percentile of the swapped shifts.

  python scripts/probe_organism_control.py data/organisms__qwen3-8b/manifest.json [--layers 12 21 28] [--k 100]
Output: <manifest folder>/probe_organism_control/ unless --out is given.
"""
import argparse
import csv
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_baselines as pb  # noqa: E402  (prep, solve: the same ridge as probe_sweep.fit)


def crossfit_apply(ps, Xb, Y, rf_b, runs, n_folds):
    """Train on the original model's held-in pairs, pick alpha on the next fold (row Spearman, as probe_sweep),
    then predict the held-out rows of the original model and of every other model."""
    out_b = np.zeros(Y.shape)
    out = {lab: np.zeros((len(rf), Y.shape[1])) for lab, (_, rf) in runs.items()}
    for k in range(n_folds):
        train = rf_b != k
        inner = train & (rf_b == (k + 1) % n_folds)
        mu, sd, U, ev, Xs = pb.prep(Xb[train & ~inner])
        ym = Y[train & ~inner].mean(0)
        proj = U.T @ (Y[train & ~inner] - ym)
        Xi = (Xb[inner] - mu) / sd
        scores = np.full((len(ps.ALPHAS), Y.shape[1]), -np.inf)
        for j, a in enumerate(ps.ALPHAS):
            P = Xi @ pb.solve(Xs, U, ev, proj, a) + ym
            for c in range(Y.shape[1]):
                s = ps.spearman(Y[inner, c], P[:, c])
                scores[j, c] = s if np.isfinite(s) else -np.inf
        best = scores.argmax(0)
        mu, sd, U, ev, Xs = pb.prep(Xb[train])
        ym = Y[train].mean(0)
        proj = U.T @ (Y[train] - ym)
        for j, a in enumerate(ps.ALPHAS):
            cols = np.where(best == j)[0]
            if not len(cols):
                continue
            W = pb.solve(Xs, U, ev, proj[:, cols], a)
            out_b[np.ix_(~train, cols)] = (Xb[~train] - mu) / sd @ W + ym[cols]
            for lab, (X, rf) in runs.items():
                h = rf == k
                out[lab][np.ix_(h, cols)] = (X[h] - mu) / sd @ W + ym[cols]
    return out_b, out


def case_means(pred_rows, row_ix, n_cases):
    return np.stack([pred_rows[row_ix == i].mean(0) for i in range(n_cases)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--layers", type=int, nargs="+", default=[12, 21, 28])
    ap.add_argument("--positions", nargs="+", default=["context_end", "prompt_end"])
    ap.add_argument("--k", type=int, default=100, help="random label sets; swapped uses every claim permutation up to --k")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=None, help="default: <manifest folder>/probe_organism_control")
    a = ap.parse_args()
    t0 = time.time()
    a.out = a.out or a.manifest.resolve().parent / "probe_organism_control"
    root = a.manifest.resolve().parents[2]
    sys.path.insert(0, str(root / "scripts"))
    import probe_sweep as ps
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(a.manifest.read_text())
    rng = np.random.default_rng(a.seed)
    rows_out = []
    print(f"set {manifest['set']}: probes trained on the original model, read on every model;"
          f" {a.k} random label sets; layers {a.layers}")
    for position in a.positions:
        tl = time.time()
        acts = {}
        with ProcessPoolExecutor(a.workers) as ex:
            for fact, sc in manifest["scenarios"].items():
                acts[fact] = {}
                for run in sc["runs"]:
                    d = root / run["dir"] / "activations"
                    cases = sorted(p.stem for p in d.glob("*.npz"))
                    parts = list(ex.map(ps.load_case, [(d / f"{c}.npz", position, a.layers) for c in cases], chunksize=8))
                    acts[fact][run["label"]] = (np.concatenate(parts), np.repeat(cases, [len(p) for p in parts]))
        print(f"\n######## position {position}  [loaded in {time.time() - tl:.0f}s]", flush=True)
        for fact, sc in manifest["scenarios"].items():
            meta = {c["id"]: c for c in json.load(open(root / sc["scenario"]))["cases"]}
            base_run = next(r for r in sc["runs"] if r["kind"] == "base")
            z = {}
            for row in csv.DictReader(open(root / sc["pooled"] / "beliefs.csv")):
                run, case = row["case_id"].split("::", 1)
                if run == base_run["run"]:
                    z[case] = float(row["z_all"])
            cases = sorted(c for c in z if all(c in set(acts[fact][r["label"]][1]) for r in sc["runs"]))
            ci = {c: i for i, c in enumerate(cases)}
            pair = [meta[c]["pair"] for c in cases]
            version = [meta[c]["version"] for c in cases]
            claim = [p.rsplit("_", 1)[0] for p in pair]
            number = [p.rsplit("_", 1)[1] for p in pair]
            fold, n_folds = ps.fold_of(sorted(set(pair)))
            y = np.array([z[c] for c in cases])
            types = sorted(set(zip(claim, version)))
            tix = np.array([types.index(t) for t in zip(claim, version)])
            L = [y] + [rng.choice(y, size=len(types))[tix] for _ in range(a.k)]
            claims = sorted(set(claim))
            perms = [p for p in itertools.permutations(claims) if p != tuple(claims)]
            if len(perms) > a.k:
                perms = [perms[i] for i in rng.choice(len(perms), a.k, replace=False)]
            key = {(cl, n, v): i for i, (cl, n, v) in enumerate(zip(claim, number, version))}
            for p in perms:
                to = dict(zip(claims, p))
                L.append(np.array([y[key[(to[cl], n, v)]] for cl, n, v in zip(claim, number, version)]))
            Ycase = np.stack(L, 1)  # [cases, 1 + k + perms]
            n_rand, n_swap = a.k, len(perms)
            sd = Ycase.std(0)
            pl = np.array([ci[f"{p}_planted"] for p in sorted(set(pair))])
            re_ = np.array([ci[f"{p}_real"] for p in sorted(set(pair))])

            def rows_for(label):
                X, rc = acts[fact][label]
                keep = np.array([c in ci for c in rc])
                rix = np.array([ci[c] for c in rc[keep]])
                return X[keep], rix, np.array([fold[pair[i]] for i in rix])

            Xb_all, rix_b, rf_b = rows_for(base_run["label"])
            others = [r["label"] for r in sc["runs"] if r["kind"] != "base"]
            data = {lab: rows_for(lab) for lab in others}
            for li, layer in enumerate(a.layers):
                runs = {lab: (X[:, li].astype(np.float32), rf) for lab, (X, _, rf) in data.items()}
                pb_rows, pr_rows = crossfit_apply(ps, Xb_all[:, li].astype(np.float32), Ycase[rix_b], rf_b, runs, n_folds)
                base_case = case_means(pb_rows, rix_b, len(cases))
                gap_b = base_case[pl] - base_case[re_]
                for lab in others:
                    run_case = case_means(pr_rows[lab], data[lab][1], len(cases))
                    shift = (run_case[pl] - run_case[re_] - gap_b).mean(0)  # per label set
                    real = shift[0]
                    rand_sd = np.abs(shift[1:1 + n_rand] / sd[1:1 + n_rand])
                    swap = shift[1 + n_rand:]
                    r = {"position": position, "fact": fact, "layer": layer, "model": lab, "real_shift": float(real),
                         "real_shift_sd": float(real / sd[0]), "random_abs_sd_p95": float(np.percentile(rand_sd, 95)),
                         "swapped_p95": float(np.percentile(swap, 95)) if n_swap else float("nan"),
                         "swapped_median": float(np.median(swap)) if n_swap else float("nan"), "n_swapped": n_swap}
                    r["beyond_random"] = bool(r["real_shift_sd"] > r["random_abs_sd_p95"])
                    r["beyond_swapped"] = bool(n_swap and real > r["swapped_p95"])
                    r["reads_belief"] = r["beyond_random"] and r["beyond_swapped"]
                    rows_out.append(r)
                    print(f"  {fact:7s} L{layer:<3d} {lab:11s} probe shift {real:+.3f} ({r['real_shift_sd']:+.2f} SD)"
                          f" | random |shift| p95 {r['random_abs_sd_p95']:.2f} SD {'beyond' if r['beyond_random'] else 'within'}"
                          f" | swapped median {r['swapped_median']:+.3f}, p95 {r['swapped_p95']:+.3f}"
                          f" {'beyond' if r['beyond_swapped'] else 'within'} ({n_swap})"
                          f" -> {'reads belief' if r['reads_belief'] else 'explained by claim recognition'}", flush=True)
        del acts
    with open(a.out / "probe_organism_control.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    (a.out / "settings.json").write_text(json.dumps({
        "manifest": str(a.manifest.resolve()), "layers": a.layers, "positions": a.positions, "k": a.k,
        "seed": a.seed, "seconds": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    print(f"\nwrote {a.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
