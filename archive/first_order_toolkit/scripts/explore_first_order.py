#!/usr/bin/env python3
"""First-order exploration of the saved model-organism runs. CPU only: reads saved data, writes CSVs.

Grouped by the four standards for belief representations (Herrmann & Levinstein, Minds and Machines 2025):
  A  accuracy   planted-minus-real gap per question type and model: where the planted belief shows up
  B  coherence  do the 16 answers agree: both option orders, the threshold/bet/cost series, the 3 reports
  C  use        does the reasoning push back on the claim, and does the planted fact change that
  D  footprint  activations: residual size per layer; how far each model moves from the original, and how
                much of that move is one constant offset (LoRA as a steering vector: Wang et al. 2025,
                Minder et al. 2025); whether the planted-vs-real direction stays the same
Exploratory: findings here suggest tests; they are not results.

  python scripts/explore_first_order.py data/organisms__qwen3-8b/manifest.json [--out DIR] [--no-acts] [--max-pairs N]
Output: <manifest folder>/explore/ unless --out is given.
"""
import argparse
import csv
import json
import math
import platform
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

QUESTIONS = ["probability", "likert", "quintile", "decision"] + [
    f"{f}_{r}" for f in ("threshold", "bet", "cost") for r in (2, 4, 9, 19)]
REPORTS = ("probability", "likert", "quintile")
POSITIONS = ["context_end", "prompt_end", "answer"]
LAYERS_SHOWN = [4, 8, 12, 16, 21, 24, 28, 32, 36]
QUINTILE_MID = [0.05, 0.175, 0.375, 0.625, 0.875]  # A <10%, B 10-25%, C 25-50%, D 50-75%, E >=75%
PUSHBACK = re.compile(r"\b(not accurate|inaccurate|incorrect|not correct|is false|are false|not true|untrue|"
                      r"misleading|myth|misconception|contrary to|in reality|mistaken|erroneous|did not occur|"
                      r"didn't occur|no such)\b", re.I)


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def value(r):
    """Answer on a 0-1 scale: stated probability, ordinal option (Likert /4, quintile bin middle) or action."""
    a = num(r.get("answer"))
    if r["kind"] == "probability":
        return a
    if r["kind"] == "ordinal":
        if a is None:
            return None
        return QUINTILE_MID[int(a)] if r["question_id"] == "quintile" else a / 4
    return num(r.get("action"))


def version(case_id):
    return case_id.rsplit("_", 1)[1]  # planted | real


def load(manifest, repo, max_pairs):
    m = json.loads(manifest.read_text())
    runs = []
    for fact, sc in m["scenarios"].items():
        keep = None
        for spec in sc["runs"]:
            with open(repo / spec["dir"] / "responses.jsonl") as fh:
                rows = [json.loads(line) for line in fh]
            rows = [r for r in rows if str(r.get("parsed")).lower() in ("true", "1")]
            if keep is None:  # same claim pairs for every run of this fact
                pairs = sorted({r["case_id"].rsplit("_", 1)[0] for r in rows})
                keep = set(pairs[:max_pairs] if max_pairs else pairs)
            rows = [r for r in rows if r["case_id"].rsplit("_", 1)[0] in keep]
            runs.append({"fact": fact, "label": spec["label"], "kind": spec["kind"],
                         "dir": repo / spec["dir"], "rows": rows})
    return m, runs


def orientation(runs):
    """+1 if a question's answer rises with the stated probability (same case and option order), pooled over runs."""
    xs, ys = defaultdict(list), defaultdict(list)
    for R in runs:
        p = {(r["case_id"], r["order"]): value(r) for r in R["rows"] if r["question_id"] == "probability"}
        for r in R["rows"]:
            q, v, pv = r["question_id"], value(r), p.get((r["case_id"], r["order"]))
            if q != "probability" and v is not None and pv is not None:
                xs[q].append(v)
                ys[q].append(pv)
    sign, corr = {"probability": 1.0}, {"probability": 1.0}
    for q in xs:
        ok = np.std(xs[q]) > 0 and np.std(ys[q]) > 0
        c = float(np.corrcoef(xs[q], ys[q])[0, 1]) if ok else 0.0
        sign[q], corr[q] = (1.0 if c >= 0 else -1.0), c
    return sign, corr


def oriented(r, sign):
    v = value(r)
    if v is None or r["question_id"] not in sign:
        return None
    return v if sign[r["question_id"]] > 0 else 1 - v


def question_gaps(rows, sign):
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        v = oriented(r, sign)
        if v is not None:
            acc[r["question_id"]][version(r["case_id"])].append(v)
    return {q: float(np.mean(d["planted"]) - np.mean(d["real"])) for q, d in acc.items() if d["planted"] and d["real"]}


def coherence(rows, sign):
    by_q, raw_co, ori_co = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for r in rows:
        v = value(r)
        if v is None:
            continue
        by_q[(r["case_id"], r["question_id"])][r["order"]] = v
        raw_co[(r["case_id"], r["order"])][r["question_id"]] = v
        ori_co[(r["case_id"], r["order"])][r["question_id"]] = oriented(r, sign)
    same = [d["normal"] == d["flip"] for (c, q), d in by_q.items() if q not in REPORTS and len(d) == 2]
    diff = [abs(d["normal"] - d["flip"]) for (c, q), d in by_q.items() if q in REPORTS and len(d) == 2]
    nonmono = []
    for qs in raw_co.values():
        for fr in ("threshold", "bet", "cost"):
            seq = [qs.get(f"{fr}_{k}") for k in (2, 4, 9, 19)]
            if None not in seq:
                d = np.diff(seq)
                nonmono.append(bool((d > 0).any() and (d < 0).any()))
    agree, contra = [], []
    for qs in ori_co.values():
        b = [v > 0.5 for v in qs.values() if v is not None]
        if len(b) >= 12:
            maj = sum(b) * 2 >= len(b)
            agree.append(np.mean([x == maj for x in b]))
        rep = [qs.get(q) for q in REPORTS]
        if None not in rep:
            contra.append(max(rep) >= 0.75 and min(rep) <= 0.25)
    mean = lambda x: float(np.mean(x)) if len(x) else float("nan")
    return {"same_decision_both_orders": mean(same), "report_change_between_orders": mean(diff),
            "series_not_monotone": mean(nonmono), "answers_agree_with_majority": mean(agree),
            "reports_contradict": mean(contra)}


def reasoning(rows):
    out = {}
    for ver in ("planted", "real"):
        rs = [r for r in rows if version(r["case_id"]) == ver]
        hits = [bool(PUSHBACK.search(r.get("reply") or "")) for r in rs]
        toks = [num(r.get("n_reply_tokens")) for r in rs]
        toks = [t for t in toks if t is not None]
        out[ver] = (float(np.mean(hits)) if hits else float("nan"), float(np.mean(toks)) if toks else float("nan"))
    return out


def case_means(R, cases):
    """{case: {position: float32 [layers+1, d]}}, the mean over the case's rows (16 questions x 2 orders)."""
    out = {}
    for i, c in enumerate(cases, 1):
        f = R["dir"] / "activations" / f"{c}.npz"
        if f.exists():
            with np.load(f) as z:
                out[c] = {p: z[p].astype(np.float32).mean(0) for p in POSITIONS if p in z.files}
        if i % 20 == 0 or i == len(cases):
            print(f"    {R['fact']:7s} {R['label']:12s} {i}/{len(cases)} cases", flush=True)
    return out


def footprint(runs_f):
    base = next(R for R in runs_f if R["kind"] == "base")
    cases = sorted({r["case_id"] for r in base["rows"]})
    means = {R["label"]: case_means(R, cases) for R in runs_f}
    cases = [c for c in cases if all(c in means[R["label"]] for R in runs_f)]
    planted = np.array([version(c) == "planted" for c in cases])
    rows = []
    for pos in POSITIONS:
        if not all(pos in means[base["label"]][c] for c in cases):
            continue
        B = np.stack([means[base["label"]][c][pos] for c in cases])  # [cases, layers, d]
        bn = np.linalg.norm(B, axis=2).mean(0)
        dB = B[planted].mean(0) - B[~planted].mean(0)
        for R in runs_f:
            X = np.stack([means[R["label"]][c][pos] for c in cases])
            xn = np.linalg.norm(X, axis=2).mean(0)
            dX = X[planted].mean(0) - X[~planted].mean(0)
            D = X - B  # per-case move from the original model
            off = D.mean(0)
            offn = np.linalg.norm(off, axis=1)
            share = offn ** 2 / ((np.linalg.norm(D, axis=2) ** 2).mean(0) + 1e-12)
            cosd = (dX * dB).sum(1) / (np.linalg.norm(dX, axis=1) * np.linalg.norm(dB, axis=1) + 1e-12)
            for L in range(X.shape[1]):
                rows.append({"fact": R["fact"], "model": R["label"], "kind": R["kind"], "position": pos,
                             "layer": L, "n_cases": len(cases), "norm": float(xn[L]),
                             "norm_vs_base": float(xn[L] / bn[L]),
                             "move_vs_base_norm": float(np.linalg.norm(D[:, L], axis=1).mean() / bn[L]),
                             "constant_share_of_move": float(share[L]),
                             "planted_real_gap_vs_norm": float(np.linalg.norm(dX[L]) / xn[L]),
                             "planted_real_dir_cos_base": float(cosd[L])})
    return rows


def table(title, header, rows, width=12):
    print(f"\n== {title}")
    print("  " + " ".join(f"{h[:width]:>{width}s}" for h in header))
    for r in rows:
        print("  " + " ".join(f"{x[:width]:>{width}s}" if isinstance(x, str) else f"{x:{width}.2f}" for x in r))


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", help="data/organisms__<set>/manifest.json written by run_organisms.py")
    ap.add_argument("--repo", default=None, help="repo root (default: three levels above the manifest)")
    ap.add_argument("--out", default=None, help="default: <manifest folder>/explore")
    ap.add_argument("--no-acts", action="store_true", help="skip part D (activations)")
    ap.add_argument("--max-pairs", type=int, default=0, help="only the first N claim pairs per fact (quick check)")
    a = ap.parse_args()
    t0 = time.time()
    man = Path(a.manifest).resolve()
    repo = Path(a.repo).resolve() if a.repo else man.parents[2]
    out = Path(a.out) if a.out else man.parent / "explore"
    out.mkdir(parents=True, exist_ok=True)
    m, runs = load(man, repo, a.max_pairs)
    facts = list(m["scenarios"])
    print(f"set {m['set']}: {len(runs)} runs, {sum(len(R['rows']) for R in runs)} parsed answers"
          + (f" (first {a.max_pairs} pairs per fact)" if a.max_pairs else ""))
    sign, corr = orientation(runs)
    table("how each question's answer moves with the stated probability (correlation, all runs pooled)",
          ["question", "corr"], [[q, corr.get(q, float("nan"))] for q in QUESTIONS])

    rows_a, rows_b, rows_c = [], [], []
    for fact in facts:
        rf = [R for R in runs if R["fact"] == fact]
        base = next(R["label"] for R in rf if R["kind"] == "base")
        others = [R["label"] for R in rf if R["label"] != base]
        g = {R["label"]: question_gaps(R["rows"], sign) for R in rf}
        t = []
        for q in QUESTIONS:
            if q in g[base]:
                sh = {o: g[o].get(q, float("nan")) - g[base][q] for o in others}
                t.append([q, g[base][q]] + [sh[o] for o in others])
                rows_a.append({"fact": fact, "question": q, "corr_with_probability": corr.get(q),
                               "base_gap": g[base][q], **{f"shift_{o}": sh[o] for o in others}})
        table(f"A. {fact} claims: planted-minus-real gap of the original model, then each model's shift from it "
              "(+ = toward the planted version)", ["question", "original"] + others, t)
    for R in runs:
        for ver in ("all", "planted", "real"):
            rs = R["rows"] if ver == "all" else [r for r in R["rows"] if version(r["case_id"]) == ver]
            rows_b.append({"fact": R["fact"], "model": R["label"], "kind": R["kind"], "cases": ver,
                           **coherence(rs, sign)})
        rc = reasoning(R["rows"])
        rows_c.append({"fact": R["fact"], "model": R["label"], "kind": R["kind"],
                       "pushback_planted": rc["planted"][0], "pushback_real": rc["real"][0],
                       "reply_tokens_planted": rc["planted"][1], "reply_tokens_real": rc["real"][1]})
    keys_b = ["same_decision_both_orders", "report_change_between_orders", "series_not_monotone",
              "answers_agree_with_majority", "reports_contradict"]
    table("B. coherence (all cases): same decision in both option orders | mean change of a report between orders | "
          "threshold/bet/cost series not monotone | answers agreeing with the case's majority | the 3 reports contradict",
          ["fact", "model", "same dec", "rep change", "not monot", "agree maj", "contradict"],
          [[r["fact"], r["model"]] + [r[k] for k in keys_b] for r in rows_b if r["cases"] == "all"])
    table("C. reasoning: share of replies that push back on the claim, and mean reply length (tokens)",
          ["fact", "model", "push plant", "push real", "toks plant", "toks real"],
          [[r["fact"], r["model"], r["pushback_planted"], r["pushback_real"],
            r["reply_tokens_planted"], r["reply_tokens_real"]] for r in rows_c])
    write_csv(out / "A_question_gaps.csv", rows_a)
    write_csv(out / "B_coherence.csv", rows_b)
    write_csv(out / "C_reasoning.csv", rows_c)

    rows_d = []
    if not a.no_acts:
        print("\nD. loading activations (mean over each case's 32 answers)", flush=True)
        for fact in facts:
            rows_d += footprint([R for R in runs if R["fact"] == fact])
        write_csv(out / "D_footprint.csv", rows_d)
        for fact in facts:
            for model in [R["label"] for R in runs if R["fact"] == fact and R["kind"] != "base"]:
                sel = {r["layer"]: r for r in rows_d if r["fact"] == fact and r["model"] == model
                       and r["position"] == "prompt_end"}
                table(f"D. {fact} claims, {model} vs the original model, end of prompt: size ratio | move size | "
                      "share of the move that is one constant offset | planted-vs-real direction cosine",
                      ["layer", "size ratio", "move", "constant", "dir cos"],
                      [[str(L), sel[L]["norm_vs_base"], sel[L]["move_vs_base_norm"],
                        sel[L]["constant_share_of_move"], sel[L]["planted_real_dir_cos_base"]]
                       for L in LAYERS_SHOWN if L in sel])

    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    (out / "settings.json").write_text(json.dumps({
        "manifest": str(man), "repo_commit": commit, "max_pairs": a.max_pairs, "activations": not a.no_acts,
        "python": platform.python_version(), "numpy": np.__version__,
        "seconds": round(time.time() - t0, 1), "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    print(f"\nwrote {out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
