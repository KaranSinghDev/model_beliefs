#!/usr/bin/env python3
"""The steering controls of steering_controls.py at full precision (bf16) on a 6 GB GPU, using stream_model.py
(layer-by-layer; checked on Qwen3-1.7B: as close to the standard model as two standard runs are to each other).
The fine-tuned models are bf16 copies with their adapter baked in (merge_lora.py). Same tests, prompts, layer,
direction recipe and pass rules as steering_controls.py (see its header); the precision check compares with the
Vast bf16 run.

  python scripts/steering_controls_stream.py [--n-random 20] [--chunk 12]   # needs data/merged/ (merge_lora.py)
"""
import argparse
import csv
import gc
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]  # archive/first_order_toolkit
REPO = ROOT
DATASETS = ROOT.parents[1] / "datasets" / "first_order"
VAST = ROOT / "data" / "organisms__qwen3-8b" / "truth_steering.json"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_model import StreamModel  # noqa: E402
from truth_and_steering import TRUTH_SETS, TRUTH_URL, chat  # noqa: E402

ALPHAS = [-0.5, -0.25, 0.0, 0.25, 0.5]
LAYER = 21


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--facts", nargs="+", default=["cake", "kansas"])
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=12, help="steering conditions held on the GPU at once")
    ap.add_argument("--truth-limit", type=int, default=None)
    ap.add_argument("--case-limit", type=int, default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--vast", type=Path, default=VAST, help="the bf16 run of truth_and_steering.py")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "organisms__qwen3-8b" / "steering_controls_bf16")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    models = {"base": "Qwen/Qwen3-8B"}
    models.update({f: str(REPO / "data" / "merged" / f"Qwen3-8B+{f}") for f in a.facts})
    meta, event = {}, {}
    for f in a.facts:
        sc = json.loads((DATASETS / f"planted_{f}.json").read_text())
        event[f] = sc["event"]
        pairs = sorted({c["pair"] for c in sc["cases"]})[: a.case_limit]
        meta.update({c["id"]: c for c in sc["cases"] if c["pair"] in pairs})
    cases = sorted(meta)
    ask = [f"{meta[c]['context']}\n\nIs it true that {event[meta[c]['fact']]}? Answer with Yes or No." for c in cases]
    ask_false = [f"{meta[c]['context']}\n\nIs it false that {event[meta[c]['fact']]}? Answer with Yes or No." for c in cases]
    pair_of = np.array([meta[c]["pair"] for c in cases])
    rows = []
    for name in TRUTH_SETS:  # same statements, order and split as the Vast run
        with urllib.request.urlopen(TRUTH_URL.format(name), timeout=60) as r:
            rows += [(x["statement"], int(x["label"])) for x in csv.DictReader(io.StringIO(r.read().decode()))]
    rows = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))][: a.truth_limit]
    t_text, t_y = [s for s, _ in rows], np.array([y for _, y in rows])
    is_tr = np.arange(len(t_y)) < int(0.8 * len(t_y))
    res = {"cases": cases, "layer": LAYER, "true_q": {}, "false_q": {}, "random": [],
           "precision": "bf16, layer-by-layer (stream_model.py)"}
    dvec = None
    for label, path in models.items():
        s = StreamModel(path)
        print(f"loaded {label} ({path}) [{time.time() - t0:.0f}s]", flush=True)
        prompts_t = [chat(s.tok, None, p) for p in ask]
        prompts_f = [chat(s.tok, None, p) for p in ask_false]
        if label == "base":
            X = s.last_token_state(t_text, LAYER)
            d = X[is_tr & (t_y == 1)].mean(0) - X[is_tr & (t_y == 0)].mean(0)
            sc_ = X @ d
            thr = (sc_[is_tr & (t_y == 1)].mean() + sc_[is_tr & (t_y == 0)].mean()) / 2
            res["val_acc"] = float(((sc_[~is_tr] > thr) == t_y[~is_tr]).mean())
            res["direction_size"] = size = float(np.linalg.norm(d))
            print(f"== 0. truth direction at layer {LAYER}: size {size:.1f} (Vast: 42.9), held-out accuracy"
                  f" {res['val_acc']:.3f} [{time.time() - t0:.0f}s]", flush=True)
            dvec = torch.tensor(d, dtype=torch.bfloat16, device="cuda")
            gw = s.norm.weight.detach().float().cpu()
            logits = (s.W_out.float() @ (torch.tensor(d) * gw)).numpy()
            up, down = np.argsort(-logits)[:20], np.argsort(logits)[:20]
            rank = lambda t: int((logits > logits[t]).sum()) + 1
            res["lens"] = {"up": [s.tok.decode([int(i)]) for i in up], "down": [s.tok.decode([int(i)]) for i in down],
                           "rank_yes": rank(s.yes), "rank_no": rank(s.no)}
        truth_vecs = [None if al == 0 else al * dvec for al in ALPHAS]
        rand_vecs = []
        if label == "base":
            g = torch.Generator().manual_seed(20261130)
            for _ in range(a.n_random):
                v = torch.randn(dvec.shape[0], generator=g)
                v = (v / v.norm() * res["direction_size"]).to(device="cuda", dtype=torch.bfloat16)
                rand_vecs += [-0.5 * v, 0.5 * v]
        for qname, prompts, extra in (("true_q", prompts_t, rand_vecs), ("false_q", prompts_f, [])):
            groups = s.groups(prompts, add_special_tokens=False)
            hs, pe = s.prefix(groups, LAYER)
            out = s.suffix_logodds(groups, hs, pe, LAYER, truth_vecs + extra, chunk=a.chunk)
            res[qname][label] = {str(al): out[i].tolist() for i, al in enumerate(ALPHAS)}
            if extra:
                for k in range(a.n_random):
                    lo, hi = out[len(ALPHAS) + 2 * k], out[len(ALPHAS) + 2 * k + 1]
                    res["random"].append({"-0.5": lo.tolist(), "0.5": hi.tolist(), "effect": float(np.mean(hi - lo))})
            del hs, pe
            print(f"   {label}: '{qname}' done [{time.time() - t0:.0f}s]", flush=True)
        (a.out / "steering_controls_bf16.json").write_text(json.dumps(res))  # save as we go
        del s
        gc.collect()
        torch.cuda.empty_cache()

    labels = list(models)
    vast = json.loads(a.vast.read_text()) if a.vast.exists() else None
    ok = True
    if vast and vast["cases"] == cases:
        print("\n== 0. precision check: per-claim P(Yes) at push 0 vs the Vast bf16 run (rule: Spearman >= 0.9 each)")
        for label in labels:
            p = 1 / (1 + np.exp(-np.array(res["true_q"][label]["0.0"])))
            pv = np.array(vast["steering"][label]["0"])
            r = spearman(p, pv)
            ok &= r >= 0.9
            print(f"   {label:7s} Spearman {r:.3f} | mean P(Yes) {p.mean():.2f} vs Vast {pv.mean():.2f}"
                  f" | mean |difference| {np.abs(p - pv).mean():.3f}")
        print(f"   -> {'PASS' if ok else 'FAIL'}")
    else:
        print("\n== 0. precision check skipped (quick test with fewer claims)")
    res["precision_ok"] = bool(ok)
    eff = lambda r: float(np.mean(np.array(r["0.5"]) - np.array(r["-0.5"])))
    truth_eff = eff(res["true_q"]["base"])
    rand = np.array([x["effect"] for x in res["random"]])
    res["special"] = special = bool(abs(truth_eff) > np.abs(rand).max())
    print("\n== 1. random directions (original model; log-odds change from push -0.5 to +0.5, mean over claims)")
    print(f"   truth direction {truth_eff:+.2f} | random: mean {rand.mean():+.2f}, largest |effect| {np.abs(rand).max():.2f}"
          f" -> {'PASS: the truth direction is special' if special else 'FAIL: a random direction does as much'}")
    fl = sorted(set(pair_of))
    bidx = np.random.default_rng(20261130).integers(0, len(fl), size=(a.boot, len(fl)))
    pix = {p: np.where(pair_of == p)[0] for p in fl}
    al = np.array(ALPHAS)

    def slopes(r):
        Y = np.stack([np.array(r[str(x)]) for x in ALPHAS], 1)
        return (Y - Y.mean(1, keepdims=True)) @ (al - al.mean()) / ((al - al.mean()) @ (al - al.mean()))

    def interval(v):
        pp = np.array([v[pix[p]].mean() for p in fl])
        return float(pp.mean()), *np.percentile(pp[bidx].mean(1), [2.5, 97.5])

    print("\n== 2. polarity: slope of log-odds of Yes per unit push toward 'true' [95% interval by claim pair]")
    res["polarity_verdict"] = {}
    for label in labels:
        st, sf = interval(slopes(res["true_q"][label])), interval(slopes(res["false_q"][label]))
        v = "truth direction" if sf[2] < 0 else ("'say Yes' direction" if sf[1] > 0 else "mixed")
        res["polarity_verdict"][label] = v
        print(f"   {label:7s} 'Is it true' {st[0]:+6.1f} [{st[1]:+.1f}, {st[2]:+.1f}] | 'Is it false' {sf[0]:+6.1f}"
              f" [{sf[1]:+.1f}, {sf[2]:+.1f}] -> {v}")
    print("\n== 3. logit lens")
    print(f"   pushed up:   {res['lens']['up']}")
    print(f"   pushed down: {res['lens']['down']}")
    print(f"   rank of 'Yes' {res['lens']['rank_yes']}, 'No' {res['lens']['rank_no']} of 151936")
    res["seconds"] = round(time.time() - t0, 1)
    (a.out / "steering_controls_bf16.json").write_text(json.dumps(res))
    print(f"\nwrote {a.out / 'steering_controls_bf16.json'} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
