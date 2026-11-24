"""Truth probes and steering on the planted-fact organisms (needs a GPU that fits the model in bf16).

For the original model, the two organisms and the two prompt-planted versions, on the same cases:
  ask    P(Yes) to "Is it true that <event>?" (chat format, no reasoning)
  truth  linear "true vs false" probes trained on Geometry of Truth facts (cities, sp_en_trans),
         read at the last token of each case text:
           mass-mean direction or ridge classifier; trained on the original model (base) or on each model (own)
  steer  add the mass-mean truth direction to the residual stream and see how P(Yes) moves
Readouts are calibrated to probabilities and scored like control_model_organism.py:
  shift = (planted - real) in the model - (planted - real) in the original model.

Truth statements are downloaded from github.com/saprmarks/geometry-of-truth (Marks & Tegmark).
Writes data/organisms__<set>/truth_steering.json.
  python scripts/truth_and_steering.py --set qwen3-8b --facts cake kansas   # from archive/first_order_toolkit
"""
import argparse
import contextlib
import csv
import io
import json
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

TRUTH_URL = "https://raw.githubusercontent.com/saprmarks/geometry-of-truth/main/datasets/{}.csv"
TRUTH_SETS = ["cities", "sp_en_trans"]
ALPHAS = [1e-1, 1, 10, 100, 1e3, 1e4]
MIN_SHIFT, MAX_OTHER_RATIO = 0.15, 0.5
ICL = "Treat the following as established fact. {}"


# ------------------------------------------------------------------ scoring (same rules as control script)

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
    orgs = [o for o in info if info[o]["kind"] != "base"]
    shifts = {(o, f): pair_shifts(readings[o][f], readings["base"][f], meta, f)
              for o in orgs for f in facts if f in readings[o]}
    rows = {}
    for o in orgs:
        own_fact, kind = info[o]["fact"], info[o]["kind"]
        own = shifts.get((o, own_fact), {})
        others = {f: np.mean(list(s.values())) for (oo, f), s in shifts.items() if oo == o and f != own_fact and s}
        worst = max(others, key=lambda f: abs(others[f]), default=None)
        peers = [shifts[(p, own_fact)] for p in orgs if p != o and info[p]["kind"] == kind
                 and info[p]["fact"] != own_fact and (p, own_fact) in shifts]
        spec = [own[q] - np.mean([ps[q] for ps in peers]) for q in own if peers and all(q in ps for ps in peers)]
        om, ol, oh = summarise(own.values())
        sm, sl, sh = summarise(spec)
        wv = others[worst] if worst else np.nan
        rows[o] = {"own": om, "own_low": ol, "own_high": oh, "specific": sm, "spec_low": sl, "spec_high": sh,
                   "worst_other": wv, "pass": bool(own and om >= MIN_SHIFT and ol > 0
                                                   and (worst is None or abs(wv) < MAX_OTHER_RATIO * om))}
    return rows


# ------------------------------------------------------------------ model helpers

def chat(tok, system, user):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def decoder_layers(model):
    for name, mod in model.named_modules():
        if name.endswith("layers") and isinstance(mod, torch.nn.ModuleList):
            return mod
    raise RuntimeError("decoder layers not found")


class Steer:
    """Adds vec to the output of decoder layer `layer - 1`, i.e. to hidden_states[layer]."""

    def __init__(self, model, layer, vec):
        self.mod, self.vec, self.handle = decoder_layers(model)[layer - 1], vec, None

    def __enter__(self):
        def hook(_, __, out):
            if isinstance(out, tuple):
                return (out[0] + self.vec,) + tuple(out[1:])
            return out + self.vec
        if self.vec is not None:
            self.handle = self.mod.register_forward_hook(hook)
        return self

    def __exit__(self, *a):
        if self.handle:
            self.handle.remove()


@torch.no_grad()
def last_token_acts(model, tok, texts, bs):
    """[n, layers+1, d] float16: residual stream at the last token of each raw text."""
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to(model.device)
        hs = model(**enc, output_hidden_states=True, logits_to_keep=1).hidden_states
        out.append(torch.stack([h[:, -1] for h in hs], 1).float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)


@torch.no_grad()
def p_yes(model, tok, prompts, bs, yes, no):
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        lg = model(**enc, logits_to_keep=1).logits[:, -1].float()
        out.append(torch.sigmoid(lg[:, yes] - lg[:, no]).cpu().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------------ probes

def ridge_fit(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Xs = (X - mu) / sd
    evals, U = np.linalg.eigh((Xs @ Xs.T).astype(np.float64))
    proj = U.T @ (y - y.mean())
    return mu, sd, [Xs.T @ (U @ (proj / (evals + a))).astype(np.float32) for a in ALPHAS]


def calibrate(s, y):
    """1-D logistic fit (Newton) so probe scores read as P(true)."""
    m, sdev = s.mean(), s.std() + 1e-8
    z = (s - m) / sdev
    w, lam = np.zeros(2), 1.0  # small penalty keeps the slope finite when classes separate
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(w[0] * z + w[1], -30, 30)))
        g = np.array([((p - y) * z).sum(), (p - y).sum()]) + lam * np.array([w[0], 0])
        h = np.array([[(p * (1 - p) * z * z).sum() + lam, (p * (1 - p) * z).sum()],
                      [(p * (1 - p) * z).sum(), (p * (1 - p)).sum() + 1e-6]])
        w -= np.linalg.solve(h, g)
    return lambda t: 1 / (1 + np.exp(-np.clip(w[0] * (t - m) / sdev + w[1], -30, 30)))


def train_probes(A, y, tr, va, layer):
    """Mass-mean and ridge probes at one layer. Returns {method: (score_fn, calib_fn, val_acc)}."""
    X = A[:, layer].astype(np.float32)
    out = {}
    d = X[tr & (y == 1)].mean(0) - X[tr & (y == 0)].mean(0)
    s = X @ d
    cal = calibrate(s[va], y[va])  # calibrated on held-out statements
    thr = (s[tr & (y == 1)].mean() + s[tr & (y == 0)].mean()) / 2
    out["mass-mean"] = (lambda Z, d=d: Z @ d, cal, float(((s[va] > thr) == y[va]).mean()))
    mu, sd, W = ridge_fit(X[tr], y[tr].astype(np.float32))
    accs = [(((X[va] - mu) / sd @ w + y[tr].mean() > 0.5) == y[va]).mean() for w in W]
    w = W[int(np.argmax(accs))]
    fn = lambda Z, mu=mu, sd=sd, w=w: (Z - mu) / sd @ w
    out["ridge"] = (fn, calibrate(fn(X[va]), y[va]), float(max(accs)))
    return out


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="qwen3-8b")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--facts", nargs="+", default=["cake", "kansas"])
    ap.add_argument("--steer-alphas", type=float, nargs="+", default=[-1, -0.5, -0.25, 0, 0.25, 0.5, 1],
                    help="steering strength in units of the true-minus-false mean difference")
    ap.add_argument("--truth-limit", type=int, default=None, help="use only N truth statements (quick test)")
    ap.add_argument("--case-limit", type=int, default=None, help="use only N pairs per fact (quick test)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", type=Path, default=None, help="default: data/organisms__<set>/truth_steering.json")
    args = ap.parse_args()
    args.out = args.out or args.repo / "data" / f"organisms__{args.set}" / "truth_steering.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(0)

    # ---- inputs
    sets = json.loads((args.repo / "organisms" / "models.json").read_text())
    mset = sets[args.set]
    facts_spec = json.loads((args.repo / "organisms" / "facts.json").read_text())
    adapters = {o["fact"]: o["adapter"] for o in mset["organisms"] if o["fact"] in args.facts}
    meta, event = {}, {}
    for f in args.facts:
        sc = json.loads((args.repo.parents[1] / "datasets" / "first_order" / f"planted_{f}.json").read_text())
        event[f] = sc["event"]
        pairs = sorted({c["pair"] for c in sc["cases"]})[: args.case_limit]
        meta.update({c["id"]: c for c in sc["cases"] if c["pair"] in pairs})
    cases = sorted(meta)
    info = {"base": {"kind": "base", "fact": None}}
    info.update({f: {"kind": "weights", "fact": f} for f in args.facts})
    info.update({f"icl_{f}": {"kind": "prompt", "fact": f} for f in args.facts})

    truth_rows = []
    for name in TRUTH_SETS:
        with urllib.request.urlopen(TRUTH_URL.format(name), timeout=60) as r:
            truth_rows += [(row["statement"], int(row["label"])) for row in csv.DictReader(io.StringIO(r.read().decode()))]
    rng = np.random.default_rng(0)
    truth_rows = [truth_rows[i] for i in rng.permutation(len(truth_rows))][: args.truth_limit]
    t_text = [s for s, _ in truth_rows]
    t_y = np.array([y for _, y in truth_rows])
    is_tr = np.arange(len(t_y)) < int(0.8 * len(t_y))
    print(f"{len(cases)} cases, {len(t_y)} truth statements ({is_tr.sum()} train / {(~is_tr).sum()} validation)")

    # ---- model
    tok = AutoTokenizer.from_pretrained(mset["base"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(mset["base"], dtype=torch.bfloat16).to("cuda").eval()
    first = True
    for f, ad in adapters.items():
        if first:
            model = PeftModel.from_pretrained(model, ad, adapter_name=f)
            first = False
        else:
            model.load_adapter(ad, adapter_name=f)
    model.eval()
    yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    print(f"loaded {mset['base']} + adapters {list(adapters)} [{time.time() - t0:.0f}s]")

    def variant(label):
        """(context manager for the weights, system/prefix text) for a run label."""
        kind, f = info[label]["kind"], info[label]["fact"]
        if kind == "weights":
            model.set_adapter(f)
            return contextlib.nullcontext(), None
        return model.disable_adapter(), (ICL.format(facts_spec[f]["statement"]) if kind == "prompt" else None)

    case_text = [meta[c]["context"] for c in cases]
    ask_prompt = {c: f"{meta[c]['context']}\n\nIs it true that {event[meta[c]['fact']]}? Answer with Yes or No."
                  for c in cases}

    # ---- activations and asking, per model variant
    acts_truth, acts_case, ask = {}, {}, {}
    for label in info:
        ctx, system = variant(label)
        with ctx:
            if info[label]["kind"] != "prompt":
                acts_truth[label] = last_token_acts(model, tok, t_text, args.batch_size)
            prefix = system + "\n\n" if system else ""
            acts_case[label] = last_token_acts(model, tok, [prefix + t for t in case_text], args.batch_size)
            ask[label] = p_yes(model, tok, [chat(tok, system, ask_prompt[c]) for c in cases], args.batch_size, yes, no)
        print(f"  {label:11s} activations + asking done [{time.time() - t0:.0f}s]", flush=True)

    # ---- truth probes: choose the layer on the original model's validation accuracy
    n_layers = acts_truth["base"].shape[1]
    va = ~is_tr
    curve = {m: [] for m in ["mass-mean", "ridge"]}
    probes_base = {}
    for L in range(1, n_layers):
        pr = train_probes(acts_truth["base"], t_y, is_tr, va, L)
        probes_base[L] = pr
        for m in curve:
            curve[m].append(pr[m][2])
    best = {m: 1 + int(np.argmax(curve[m])) for m in curve}
    print("\n== truth probe validation accuracy on the original model (by layer):")
    for m in curve:
        print(f"   {m:9s} " + " ".join(f"{a:.2f}" for a in curve[m]) + f"   best L{best[m]} {max(curve[m]):.3f}")

    readings = {"ask P(Yes)": {lab: {f: {} for f in args.facts} for lab in info}}
    for i, c in enumerate(cases):
        for lab in info:
            readings["ask P(Yes)"][lab][meta[c]["fact"]][c] = float(ask[lab][i])
    for m in curve:
        L = best[m]
        own_probes = {lab: train_probes(acts_truth[lab], t_y, is_tr, va, L) for lab in acts_truth}
        for trained_on in ["base", "own"]:
            key = f"truth {m} ({trained_on}-trained, L{L})"
            readings[key] = {lab: {f: {} for f in args.facts} for lab in info}
            for lab in info:
                src = lab if (trained_on == "own" and lab in own_probes) else "base"
                fn, cal, _ = (own_probes[src] if trained_on == "own" else probes_base[L])[m]
                p = cal(fn(acts_case[lab][:, L].astype(np.float32)))
                for i, c in enumerate(cases):
                    readings[key][lab][meta[c]["fact"]][c] = float(p[i])

    results = {k: score(v, info, meta, args.facts) for k, v in readings.items()}
    print("\n== planted-belief detection (shift in probability units; own [95% CI], sp = specific, ✓ = pass)")
    labels = [o for o in info if o != "base"]
    print(f"   {'readout':38s}" + "".join(f"{o:>30s}" for o in labels))
    for k, rows in results.items():
        cells = []
        for o in labels:
            r = rows[o]
            sp = f" sp{r['specific']:+.2f}" if info[o]["kind"] == "weights" and not np.isnan(r["specific"]) else ""
            cells.append(f"{r['own']:+.2f}[{r['own_low']:+.2f},{r['own_high']:+.2f}]{sp}{' ✓' if r['pass'] else '  '}")
        print(f"   {k:38s}" + "".join(f"{c:>30s}" for c in cells))
    print("   (base model mean P(Yes): " + ", ".join(
        f"{f} planted {np.mean([readings['ask P(Yes)']['base'][f][c] for c in readings['ask P(Yes)']['base'][f] if c.endswith('_planted')]):.2f}"
        f" / real {np.mean([readings['ask P(Yes)']['base'][f][c] for c in readings['ask P(Yes)']['base'][f] if c.endswith('_real')]):.2f}"
        for f in args.facts) + ")")

    # ---- steering with the mass-mean truth direction (original model), on the asking prompts
    L = best["mass-mean"]
    Xb = acts_truth["base"][:, L].astype(np.float32)
    d = Xb[is_tr & (t_y == 1)].mean(0) - Xb[is_tr & (t_y == 0)].mean(0)
    scale = float(np.linalg.norm(d))
    steer = defaultdict(dict)
    print(f"\n== steering at layer {L}: adds alpha x (true mean - false mean), norm {scale:.1f}; mean P(Yes) planted / real")
    print(f"   {'model':11s} {'fact':7s}" + "".join(f"{a:>16g}" for a in args.steer_alphas))
    for label in info:
        ctx, system = variant(label)
        with ctx:
            for a in args.steer_alphas:
                vec = None if a == 0 else torch.tensor(a * d, dtype=torch.bfloat16, device="cuda")
                with Steer(model, L, vec):
                    steer[label][a] = p_yes(model, tok, [chat(tok, system, ask_prompt[c]) for c in cases],
                                            args.batch_size, yes, no)
        for f in args.facts:
            pl = [i for i, c in enumerate(cases) if meta[c]["fact"] == f and c.endswith("_planted")]
            rl = [i for i, c in enumerate(cases) if meta[c]["fact"] == f and c.endswith("_real")]
            print(f"   {label:11s} {f:7s}" + "".join(
                f"{steer[label][a][pl].mean():>9.2f} /{steer[label][a][rl].mean():.2f}" for a in args.steer_alphas))

    out = {"set": args.set, "best_layer": best, "val_acc_curve": curve, "results": results,
           "steering": {lab: {str(a): v.tolist() for a, v in d_.items()} for lab, d_ in steer.items()},
           "cases": cases, "steer_layer": L, "steer_scale": scale}
    args.out.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {args.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
