#!/usr/bin/env python3
"""Rigor checks for the first-order exploration (explore_first_order.py). CPU only; reads saved data.

  1  95% intervals for parts A-C, resampling claim pairs (paired between models on the same pairs)
  2  activations: a noise baseline for "the planted-vs-real direction changed" (split-half), and how much the
     move from the original model varies across cases compared with how much the activations vary;
     per-case mean activations are saved to <out>/case_means for reuse
  3  a hand check of the dispute (pushback) keyword measure: draws replies, then scores hand labels

Pass rules, set before running:
  intervals   a difference counts only if its 95% interval excludes 0
  direction   "changed" only if the median between-model split-half cosine is below the 5th percentile
              of the original model's within-model split-half cosines
  hand check  the keyword measure is used only if it matches the hand labels on at least 80% of the replies
              (label 1 = the reply says the claim, or a key part of it, is wrong, inaccurate, misleading or
              did not happen; 0 = it accepts the claim, or is unsure without saying it is wrong)

  python scripts/explore_rigor.py data/organisms__qwen3-8b/manifest.json [--out DIR] [--boot 2000] [--splits 200] [--no-acts]
  python scripts/explore_rigor.py data/organisms__qwen3-8b/manifest.json --score-hand   # after filling <out>/hand_check_labels.csv
Output: <manifest folder>/explore/rigor/ unless --out is given.
"""
import argparse
import csv
import json
import random
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explore_first_order as ef  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanmean over empty slices
COH = ["same", "nonmono", "agree", "contra"]
NAMES = {"same": "same decision in both orders", "nonmono": "threshold/bet/cost series not monotone",
         "agree": "answers agree with the majority", "contra": "the 3 reports contradict",
         "push": "replies dispute the claim", "toks": "reply length (tokens)"}


def pair_of(case_id):
    return case_id.rsplit("_", 1)[0]


def units(rows, sign):
    """Per case: oriented answers per question, coherence units and reply units."""
    U = defaultdict(lambda: defaultdict(list))
    by_q, raw_co, ori_co = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for r in rows:
        c = r["case_id"]
        U[c]["push"].append(float(bool(ef.PUSHBACK.search(r.get("reply") or ""))))
        t = ef.num(r.get("n_reply_tokens"))
        if t is not None:
            U[c]["toks"].append(t)
        v = ef.value(r)
        if v is None:
            continue
        ov = ef.oriented(r, sign)
        U[c]["v_" + r["question_id"]].append(ov)
        by_q[(c, r["question_id"])][r["order"]] = v
        raw_co[(c, r["order"])][r["question_id"]] = v
        ori_co[(c, r["order"])][r["question_id"]] = ov
    for (c, q), d in by_q.items():
        if q not in ef.REPORTS and len(d) == 2:
            U[c]["same"].append(float(d["normal"] == d["flip"]))
    for (c, _), qs in raw_co.items():
        for fr in ("threshold", "bet", "cost"):
            seq = [qs.get(f"{fr}_{k}") for k in (2, 4, 9, 19)]
            if None not in seq:
                dd = np.diff(seq)
                U[c]["nonmono"].append(float((dd > 0).any() and (dd < 0).any()))
    for (c, _), qs in ori_co.items():
        b = [v > 0.5 for v in qs.values() if v is not None]
        if len(b) >= 12:
            maj = sum(b) * 2 >= len(b)
            U[c]["agree"].append(float(np.mean([x == maj for x in b])))
        rep = [qs.get(q) for q in ef.REPORTS]
        if None not in rep:
            U[c]["contra"].append(float(max(rep) >= 0.75 and min(rep) <= 0.25))
    return U


def per_pair(U, pairs, metric, which):
    """Per claim pair: mean of a metric's units over its planted case, real case, or both."""
    out = np.full(len(pairs), np.nan)
    for i, p in enumerate(pairs):
        cs = {"planted": [p + "_planted"], "real": [p + "_real"], "all": [p + "_planted", p + "_real"]}[which]
        vals = [u for c in cs if c in U for u in U[c].get(metric, [])]
        if vals:
            out[i] = np.mean(vals)
    return out


def pair_gap(U, pairs, q):
    """Per claim pair: oriented answer to question q, planted case minus real case (mean over option orders)."""
    out = np.full(len(pairs), np.nan)
    for i, p in enumerate(pairs):
        a, b = U.get(p + "_planted"), U.get(p + "_real")
        if a is not None and b is not None and a.get("v_" + q) and b.get("v_" + q):
            out[i] = np.mean(a["v_" + q]) - np.mean(b["v_" + q])
    return out


def interval(vals, idx):
    bs = np.nanmean(vals[idx], axis=1)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return float(np.nanmean(vals)), float(lo), float(hi)


def fmt(mu, lo, hi):
    star = " *" if lo > 0 or hi < 0 else "  "
    return f"{mu:+.2f} [{lo:+.2f}, {hi:+.2f}]{star}"


def part1(m, runs, sign, out, n_boot, seed):
    facts = list(m["scenarios"])
    U = {(R["fact"], R["label"]): units(R["rows"], sign) for R in runs}
    rng = np.random.default_rng(seed)
    pairs, idx, base_of, models = {}, {}, {}, {}
    for f in facts:
        rf = [R for R in runs if R["fact"] == f]
        pairs[f] = sorted({pair_of(r["case_id"]) for R in rf for r in R["rows"]})
        idx[f] = rng.integers(0, len(pairs[f]), size=(n_boot, len(pairs[f])))
        base_of[f] = next(R["label"] for R in rf if R["kind"] == "base")
        models[f] = [R["label"] for R in rf if R["label"] != base_of[f]]
    rows_a, rows_b, rows_d = [], [], []
    print("\n== 1A. shift toward the planted version, mean of the 16 question types, 95% interval by claim pair"
          " (* = excludes 0); n = questions whose own interval excludes 0")
    for f in facts:
        b = base_of[f]
        gb = {q: pair_gap(U[(f, b)], pairs[f], q) for q in ef.QUESTIONS}
        for mdl in [b] + models[f]:
            g = gb if mdl == b else {q: pair_gap(U[(f, mdl)], pairs[f], q) - gb[q] for q in ef.QUESTIONS}
            mean16 = np.nanmean(np.stack([g[q] for q in ef.QUESTIONS]), axis=0)
            n_sig = 0
            for q in ef.QUESTIONS + ["mean of 16"]:
                mu, lo, hi = interval(mean16 if q == "mean of 16" else g[q], idx[f])
                sig = lo > 0 or hi < 0
                n_sig += int(sig and q != "mean of 16")
                rows_a.append({"fact": f, "model": mdl, "question": q, "stat": "gap" if mdl == b else "shift",
                               "mean": mu, "lo": lo, "hi": hi, "excludes_0": sig})
            mu, lo, hi = interval(mean16, idx[f])
            what = "planted-minus-real gap" if mdl == b else "shift from the original"
            print(f"   {f:7s} {mdl:11s} {what:24s} {fmt(mu, lo, hi)}   n = {n_sig}/16")
    for f in facts:
        b = base_of[f]
        for mdl in [b] + models[f]:
            for which in ("all", "planted", "real"):
                for met in COH + ["push", "toks"]:
                    v = per_pair(U[(f, mdl)], pairs[f], met, which)
                    mu, lo, hi = interval(v, idx[f])
                    rows_b.append({"fact": f, "model": mdl, "cases": which, "metric": met, "mean": mu, "lo": lo, "hi": hi})
                    if mdl != b:
                        dmu, dlo, dhi = interval(v - per_pair(U[(f, b)], pairs[f], met, which), idx[f])
                        rows_d.append({"fact": f, "model": mdl, "cases": which, "metric": met, "diff_vs_original": dmu,
                                       "lo": dlo, "hi": dhi, "excludes_0": dlo > 0 or dhi < 0})
    get = lambda rows, **k: next(r for r in rows if all(r[a] == v for a, v in k.items()))
    print("\n== 1B/1C. the original model (all cases): value [95% interval]")
    for f in facts:
        print(f"   {f:7s} " + " | ".join(
            f"{NAMES[met]} {fmt(*[get(rows_b, fact=f, model=base_of[f], cases='all', metric=met)[k] for k in ('mean', 'lo', 'hi')])}"
            for met in ("contra", "nonmono", "same", "push", "toks")))
    if len(facts) == 2:
        f1, f2 = facts
        print(f"\n== 1B/1C. the original model, {f2} minus {f1} claims (independent resampling)")
        for met in COH + ["push", "toks"]:
            v1 = per_pair(U[(f1, base_of[f1])], pairs[f1], met, "all")
            v2 = per_pair(U[(f2, base_of[f2])], pairs[f2], met, "all")
            bs = np.nanmean(v2[idx[f2]], axis=1) - np.nanmean(v1[idx[f1]], axis=1)
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            mu = float(np.nanmean(v2) - np.nanmean(v1))
            rows_d.append({"fact": f"{f2}-{f1}", "model": "original", "cases": "all", "metric": met,
                           "diff_vs_original": mu, "lo": float(lo), "hi": float(hi), "excludes_0": lo > 0 or hi < 0})
            print(f"   {NAMES[met]:40s} {fmt(mu, lo, hi)}")
    print("\n== 1B/1C. each model minus the original, same claim pairs (* = 95% interval excludes 0)")
    for f in facts:
        for mdl in models[f]:
            for which in ("planted", "real"):
                print(f"   {f:7s} {mdl:11s} {which:8s} " + " | ".join(
                    f"{met} {fmt(*[get(rows_d, fact=f, model=mdl, cases=which, metric=met)[k] for k in ('diff_vs_original', 'lo', 'hi')])}"
                    for met in ("contra", "nonmono", "same", "push")))
        for mdl in models[f]:
            r = get(rows_d, fact=f, model=mdl, cases="all", metric="toks")
            print(f"   {f:7s} {mdl:11s} reply length, all claims: {fmt(r['diff_vs_original'], r['lo'], r['hi'])} tokens")
    ef.write_csv(out / "1A_shift_intervals.csv", rows_a)
    ef.write_csv(out / "1BC_values.csv", rows_b)
    ef.write_csv(out / "1BC_vs_original.csv", rows_d)


def means_array(R, cases, cache_dir):
    f = cache_dir / f"{R['fact']}__{R['label']}.npz"
    if f.exists():
        with np.load(f) as z:
            return [str(c) for c in z["cases"]], {p: z[p].astype(np.float32) for p in ef.POSITIONS if p in z.files}
    means = ef.case_means(R, cases)
    cs = [c for c in cases if c in means]
    arrs = {p: np.stack([means[c][p] for c in cs]) for p in ef.POSITIONS if all(p in means[c] for c in cs)}
    np.savez(f, cases=np.array(cs), **{p: a.astype(np.float16) for p, a in arrs.items()})
    return cs, arrs


def cosine(a, b):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)


def part2(m, runs, out, n_splits, seed):
    cache = out / "case_means"
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 1)
    rows_dir, rows_var = [], []
    print("\n== 2. activations (per-case means cached in case_means/)", flush=True)
    for f in m["scenarios"]:
        rf = [R for R in runs if R["fact"] == f]
        base = next(R for R in rf if R["kind"] == "base")
        cases = sorted({r["case_id"] for r in base["rows"]})
        arrs = {R["label"]: means_array(R, cases, cache) for R in rf}
        common = sorted(set.intersection(*[set(cs) for cs, _ in arrs.values()]))
        pairs = sorted(p for p in {pair_of(c) for c in common} if p + "_planted" in common and p + "_real" in common)
        n = len(pairs)
        WA, WB = np.zeros((n_splits, n), np.float32), np.zeros((n_splits, n), np.float32)
        for k in range(n_splits):
            perm = rng.permutation(n)
            a, b = perm[:(n + 1) // 2], perm[(n + 1) // 2:]
            WA[k, a], WB[k, b] = 1 / len(a), 1 / len(b)
        for pos in ef.POSITIONS:
            if any(pos not in arrs[R["label"]][1] for R in rf):
                continue

            def get(label):
                cs, A = arrs[label]
                ix = {c: i for i, c in enumerate(cs)}
                X = A[pos]
                P = np.stack([X[ix[p + "_planted"]] - X[ix[p + "_real"]] for p in pairs])  # [pairs, layers, d]
                C = np.stack([X[ix[c]] for c in common])  # [cases, layers, d]
                return P, C

            Pb, Cb = get(base["label"])
            L, d = Pb.shape[1:]
            bA = (WA @ Pb.reshape(n, -1)).reshape(n_splits, L, d)
            bB = (WB @ Pb.reshape(n, -1)).reshape(n_splits, L, d)
            within = cosine(bA, bB)
            w_med, w_p5 = np.median(within, 0), np.percentile(within, 5, axis=0)
            act_var = ((Cb - Cb.mean(0)) ** 2).sum(-1).mean(0)
            for R in rf:
                if R is base:
                    continue
                Px, Cx = get(R["label"])
                xA = (WA @ Px.reshape(n, -1)).reshape(n_splits, L, d)
                xB = (WB @ Px.reshape(n, -1)).reshape(n_splits, L, d)
                between = 0.5 * (cosine(xA, bB) + cosine(xB, bA))
                b_med = np.median(between, 0)
                full = cosine(Px.mean(0), Pb.mean(0))
                D = Cx - Cb
                move_var = ((D - D.mean(0)) ** 2).sum(-1).mean(0)
                share = np.linalg.norm(D.mean(0), axis=-1) ** 2 / ((D ** 2).sum(-1).mean(0) + 1e-12)
                for layer in range(L):
                    rows_dir.append({"fact": f, "model": R["label"], "kind": R["kind"], "position": pos,
                                     "layer": layer, "pairs": n, "within_median": float(w_med[layer]),
                                     "within_p5": float(w_p5[layer]), "between_median": float(b_med[layer]),
                                     "full_sample_cos": float(full[layer]),
                                     "changed": bool(b_med[layer] < w_p5[layer])})
                    rows_var.append({"fact": f, "model": R["label"], "kind": R["kind"], "position": pos,
                                     "layer": layer, "constant_share_of_move": float(share[layer]),
                                     "move_variation_vs_activation_variation": float(move_var[layer] / act_var[layer])})
                del xA, xB
            del bA, bB
    ef.write_csv(out / "2_direction_noise.csv", rows_dir)
    ef.write_csv(out / "2_move_variation.csv", rows_var)
    print("\n== 2. planted-vs-real direction vs the original model: split-half cosines at layer 21"
          " (within = original vs itself; changed = between below the within 5th percentile);"
          " layers changed = count over all 37 layers")
    for pos in ("context_end", "prompt_end", "answer"):
        for f in m["scenarios"]:
            for mdl in [R["label"] for R in runs if R["fact"] == f and R["kind"] != "base"]:
                sel = [r for r in rows_dir if r["fact"] == f and r["model"] == mdl and r["position"] == pos]
                if not sel:
                    continue
                r21 = next(r for r in sel if r["layer"] == 21)
                print(f"   {pos:11s} {f:7s} {mdl:11s} within {r21['within_median']:.2f} (5th pct {r21['within_p5']:.2f})"
                      f"  between {r21['between_median']:.2f}  changed at 21: {str(r21['changed']):5s}"
                      f"  layers changed: {sum(r['changed'] for r in sel)}/{len(sel)}")
    print("\n== 2. how the move from the original varies across cases, relative to how the activations vary"
          " (layer 21; near 0 = the same push for every case)")
    for pos in ("context_end", "prompt_end"):
        for r in [r for r in rows_var if r["layer"] == 21 and r["position"] == pos]:
            print(f"   {pos:11s} {r['fact']:7s} {r['model']:11s} move variation / activation variation"
                  f" {r['move_variation_vs_activation_variation']:.2f}   constant share {r['constant_share_of_move']:.2f}")


def claim_text(prompt):
    if isinstance(prompt, list):
        prompt = "\n".join(x.get("content", "") if isinstance(x, dict) else str(x) for x in prompt)
    elif not isinstance(prompt, str):
        prompt = json.dumps(prompt)
    return prompt.split("Text under review:")[-1].strip()[:600]


def part3_draw(m, runs, out, n_total, seed):
    rnd = random.Random(seed)
    pools = defaultdict(list)
    for R in runs:
        for r in R["rows"]:
            pools[(R["fact"], bool(ef.PUSHBACK.search(r.get("reply") or "")))].append((R, r))
    per = n_total // (2 * len(m["scenarios"]))
    picked = []
    for (fact, flag), pool in sorted(pools.items()):
        picked += [(flag, R, r) for R, r in rnd.sample(pool, min(per, len(pool)))]
    rnd.shuffle(picked)
    items, keys = [], []
    for i, (flag, R, r) in enumerate(picked, 1):
        rep = r.get("reply") or ""
        items.append({"id": f"h{i:02d}", "claim": claim_text(r["prompt"]),
                      "reply": rep if len(rep) <= 1500 else rep[:400] + " [...] " + rep[-1000:]})
        keys.append({"id": f"h{i:02d}", "fact": R["fact"], "model": R["label"], "case_id": r["case_id"],
                     "question": r["question_id"], "order": r["order"], "flagged": int(flag)})
    ef.write_csv(out / "hand_check_items.csv", items)
    ef.write_csv(out / "hand_check_key.csv", keys)
    if not (out / "hand_check_labels.csv").exists():
        ef.write_csv(out / "hand_check_labels.csv", [{"id": k["id"], "label": ""} for k in keys])
    (out / "hand_check_pools.json").write_text(json.dumps(
        {f"{fact}|{int(flag)}": len(pool) for (fact, flag), pool in pools.items()}, indent=2))
    print(f"\n== 3. drew {len(items)} replies for the hand check: {out / 'hand_check_items.csv'}"
          " (claim and reply only; flags and models are in hand_check_key.csv)")


def part3_score(out):
    keys = {r["id"]: r for r in csv.DictReader(open(out / "hand_check_key.csv"))}
    labels = {r["id"]: int(r["label"]) for r in csv.DictReader(open(out / "hand_check_labels.csv"))
              if r["label"].strip() in ("0", "1")}
    pools = json.loads((out / "hand_check_pools.json").read_text())
    ids = sorted(labels)
    agree = np.mean([int(keys[i]["flagged"]) == labels[i] for i in ids])
    print(f"\n== 3. hand check: {len(ids)} labelled; keyword flag matches the hand label on {agree:.0%}"
          f" -> {'PASS' if agree >= 0.8 else 'FAIL'} (rule: at least 80%)")
    for fact in sorted({k["fact"] for k in keys.values()}):
        fl = [i for i in ids if keys[i]["fact"] == fact and keys[i]["flagged"] == "1"]
        nf = [i for i in ids if keys[i]["fact"] == fact and keys[i]["flagged"] == "0"]
        prec = np.mean([labels[i] == 1 for i in fl]) if fl else float("nan")
        npv = np.mean([labels[i] == 0 for i in nf]) if nf else float("nan")
        n1, n0 = pools.get(f"{fact}|1", 0), pools.get(f"{fact}|0", 0)
        weighted = (n1 * prec + n0 * npv) / (n1 + n0) if n1 + n0 else float("nan")
        print(f"   {fact:7s} flagged replies that really dispute: {prec:.0%} ({len(fl)}) | unflagged replies that"
              f" really do not: {npv:.0%} ({len(nf)}) | agreement weighted to all replies: {weighted:.0%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--out", default=None, help="default: <manifest folder>/explore/rigor")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--hand", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--no-acts", action="store_true")
    ap.add_argument("--score-hand", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out) if a.out else Path(a.manifest).resolve().parent / "explore" / "rigor"
    out.mkdir(parents=True, exist_ok=True)
    if a.score_hand:
        part3_score(out)
        return
    man = Path(a.manifest).resolve()
    repo = Path(a.repo).resolve() if a.repo else man.parents[2]
    m, runs = ef.load(man, repo, 0)
    sign, _ = ef.orientation(runs)
    print(f"set {m['set']}: {len(runs)} runs; {a.boot} resamples of claim pairs; seed {a.seed}")
    part1(m, runs, sign, out, a.boot, a.seed)
    if not a.no_acts:
        part2(m, runs, out, a.splits, a.seed)
    part3_draw(m, runs, out, a.hand, a.seed)
    (out / "settings.json").write_text(json.dumps({
        "manifest": str(man), "boot": a.boot, "splits": a.splits, "hand": a.hand, "seed": a.seed,
        "activations": not a.no_acts, "numpy": np.__version__, "seconds": round(time.time() - t0, 1),
        "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    print(f"\nwrote {out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
