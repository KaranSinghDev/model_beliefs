#!/usr/bin/env python3
"""Steering-vector controls on Qwen3-8B in 4-bit (6 GB GPU). Same prompts, layer, hook and direction recipe as
scripts/truth_and_steering.py (the Vast run), so the numbers can be compared.

  0  precision check  rebuild the truth direction (true minus false Geometry of Truth statements, layer 21) on the
                      4-bit model; compare its size and P(Yes) at push 0 with the saved bf16 Vast run
  1  random           20 random directions of the same size as the truth direction, pushed -0.5 and +0.5
  2  polarity         ask "Is it false that ...?" while steering with the truth direction
  3  logit lens       which output tokens the direction pushes up and down
Everything is read as the log-odds logit(Yes) - logit(No), so nothing saturates. The direction is learned on the
original model; the truth-direction and polarity runs are repeated on the two fine-tuned models.

Pass rules, set before running:
  precision  4-bit matches the Vast run if, for each of the 3 models, the Spearman correlation of per-claim P(Yes)
             at push 0 is at least 0.9; otherwise results are compared only within this 4-bit run
  special    the truth direction is special if its effect on the original model (log-odds change from push -0.5
             to +0.5, mean over claims) is larger than that of all 20 random directions (in absolute value)
  truth      on "Is it false that ...?", pushing toward true must LOWER the log-odds of Yes: the 95% interval
             (resampling claim pairs) of the slope is below 0 -> truth direction; above 0 -> "say Yes" direction;
             otherwise mixed
  lens       descriptive: list the top 20 tokens pushed up and down; note if Yes/True-like tokens lead

  python scripts/steering_controls.py [--set qwen3-8b] [--layer 21] [--no-quantize] [--truth-limit N] [--case-limit N] [--n-random 20] [--batch-size 16]
"""
import argparse
import csv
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
from truth_and_steering import ICL, TRUTH_SETS, TRUTH_URL, Steer, chat  # noqa: E402

ALPHAS = [-0.5, -0.25, 0.0, 0.25, 0.5]
LAYER = 21


def load_model(base, adapters, quantize=True):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                           llm_int8_enable_fp32_cpu_offload=True)
    # the two word tables (embedding, output) stay in RAM; everything else on the GPU
    dmap = {"model.embed_tokens": "cpu", "model.layers": "cuda:0", "model.norm": "cuda:0", "model.rotary_emb": "cuda:0",
            "lm_head": "cpu"}
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=q if quantize else None, device_map=dmap,
                                                 dtype=torch.bfloat16)
    names = list(adapters)
    # PEFT re-plans the placement when part of the model is in RAM; give it the same plan so the layers stay on the GPU
    pmap = {f"base_model.model.{k}": v for k, v in dmap.items()}
    model = PeftModel.from_pretrained(model, adapters[names[0]], adapter_name=names[0], device_map=pmap)
    for n in names[1:]:
        model.load_adapter(adapters[n], adapter_name=n)
    where = {str(p.device) for n, p in model.named_parameters() if ".layers." in n}
    if where != {"cuda:0"}:
        raise RuntimeError(f"decoder layers (with adapters) are on {where}, not the GPU")
    # The offloaded word tables would be copied to the GPU on every pass. Replace them: look up input words on the
    # CPU, and read only the Yes and No rows of the output table on the GPU (the full table is kept for the lens).
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    path = Path(snapshot_download(base, local_files_only=True))
    wmap = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

    def get(key):
        with safe_open(str(path / wmap[key]), framework="pt") as fh:
            return fh.get_tensor(key)

    inner = model.base_model.model
    inner.model.embed_tokens = CpuEmbedding(get("model.embed_tokens.weight"))
    W = get("lm_head.weight") if "lm_head.weight" in wmap else get("model.embed_tokens.weight")  # tied
    yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    head = torch.nn.Linear(W.shape[1], 2, bias=False, dtype=torch.bfloat16, device="cuda:0")
    head.weight.data = W[[yes, no]].to("cuda:0", torch.bfloat16)
    inner.lm_head = head
    for n, p in model.named_parameters():  # adapter weights load as float32; the model computes in bf16
        if "lora_" in n:
            p.data = p.data.to(torch.bfloat16)
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return tok, model.eval(), W, (yes, no)


class CpuEmbedding(torch.nn.Module):
    """Input-word lookup on the CPU (bf16); the result goes to the GPU."""

    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w.to(torch.bfloat16), requires_grad=False)

    def forward(self, ids):
        return torch.nn.functional.embedding(ids.to("cpu"), self.weight).to("cuda:0")


@torch.no_grad()
def layer_acts(model, tok, texts, bs, layer):
    """Residual stream hidden_states[layer] at the last token of each raw text, float32 [n, d]."""
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to("cuda:0")
        hs = model(**enc, output_hidden_states=True, logits_to_keep=1).hidden_states
        out.append(hs[layer][:, -1].float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def yes_logodds(model, tok, prompts, bs, yes, no):
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        lg = model(**enc, logits_to_keep=1).logits[:, -1].float()
        out.append((lg[:, yes] - lg[:, no]).cpu().numpy())
    return np.concatenate(out)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="qwen3-8b")
    ap.add_argument("--facts", nargs="+", default=["cake", "kansas"])
    ap.add_argument("--truth-limit", type=int, default=None)
    ap.add_argument("--case-limit", type=int, default=None, help="pairs per fact (quick test)")
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--layer", type=int, default=21, help="steering layer (21 of 36 on 8B; same depth on 1.7B is 16 of 28)")
    ap.add_argument("--no-quantize", action="store_true", help="load in bf16 (only if it fits)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--vast", type=Path, default=VAST, help="the bf16 run of truth_and_steering.py")
    ap.add_argument("--out", type=Path, default=None, help="default: data/organisms__<set>/steering_controls_<4bit|bf16>")
    a = ap.parse_args()
    global LAYER
    LAYER = a.layer
    a.out = a.out or ROOT / "data" / f"organisms__{a.set}" / ("steering_controls_bf16" if a.no_quantize else "steering_controls_4bit")
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(0)
    mset = json.loads((REPO / "organisms" / "models.json").read_text())[a.set]
    facts_spec = json.loads((REPO / "organisms" / "facts.json").read_text())
    adapters = {o["fact"]: o["adapter"] for o in mset["organisms"] if o["fact"] in a.facts}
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
    rng = np.random.default_rng(0)
    rows = [rows[i] for i in rng.permutation(len(rows))][: a.truth_limit]
    t_text, t_y = [s for s, _ in rows], np.array([y for _, y in rows])
    is_tr = np.arange(len(t_y)) < int(0.8 * len(t_y))

    tok, model, W_out, (yes_id, no_id) = load_model(mset["base"], adapters, quantize=not a.no_quantize)
    yes, no = 0, 1  # rows of the 2-row output head
    print(f"loaded {mset['base']} in 4-bit + adapters {list(adapters)} [{time.time() - t0:.0f}s];"
          f" GPU memory {torch.cuda.memory_allocated() / 2**30:.2f} GiB; {len(cases)} claims, {len(t_y)} truth statements",
          flush=True)

    def variant(label):
        if label == "base":
            return model.disable_adapter()
        model.set_adapter(label)
        return torch.no_grad()

    # ---- 0: the truth direction on the 4-bit original model
    with model.disable_adapter():
        X = layer_acts(model, tok, t_text, a.batch_size, LAYER)
    d = X[is_tr & (t_y == 1)].mean(0) - X[is_tr & (t_y == 0)].mean(0)
    s = X @ d
    thr = (s[is_tr & (t_y == 1)].mean() + s[is_tr & (t_y == 0)].mean()) / 2
    val_acc = float(((s[~is_tr] > thr) == t_y[~is_tr]).mean())
    size = float(np.linalg.norm(d))
    print(f"\n== 0. truth direction at layer {LAYER}: size {size:.1f} (Vast bf16 8B: 42.9), held-out accuracy {val_acc:.3f}"
          f" [{time.time() - t0:.0f}s]", flush=True)
    dvec = torch.tensor(d, dtype=torch.bfloat16, device="cuda")

    def run(label, prompts, vec):
        with variant(label):
            with Steer(model, LAYER, vec):
                return yes_logodds(model, tok, prompts, a.batch_size, yes, no)

    res = {"cases": cases, "layer": LAYER, "direction_size": size, "val_acc": val_acc, "true_q": {}, "false_q": {}, "random": []}
    models = ["base"] + list(adapters)
    for label in models:
        res["true_q"][label] = {str(al): run(label, ask, None if al == 0 else al * dvec).tolist() for al in ALPHAS}
        res["false_q"][label] = {str(al): run(label, ask_false, None if al == 0 else al * dvec).tolist() for al in ALPHAS}
        print(f"   {label:7s} truth direction on 'Is it true' and 'Is it false' done [{time.time() - t0:.0f}s]", flush=True)

    vast = json.loads(a.vast.read_text()) if a.vast.exists() else None
    precision_ok = True
    if vast and vast["cases"] == cases and a.set == "qwen3-8b":
        print("\n== 0. precision check: per-claim P(Yes) at push 0, 4-bit vs Vast bf16 (rule: Spearman >= 0.9 for each)")
        for label in models:
            p4 = 1 / (1 + np.exp(-np.array(res["true_q"][label]["0.0"])))
            pv = np.array(vast["steering"][label]["0"])
            r = spearman(p4, pv)
            precision_ok &= r >= 0.9
            print(f"   {label:7s} Spearman {r:.3f} | mean P(Yes) 4-bit {p4.mean():.2f} vs Vast {pv.mean():.2f}"
                  f" | mean |difference| {np.abs(p4 - pv).mean():.3f}")
        print(f"   -> {'PASS: 4-bit matches the Vast run' if precision_ok else 'FAIL: compare only within this run'}")
    else:
        print("\n== 0. precision check skipped (Vast file missing or a quick test with fewer claims)")

    # ---- 1: random directions on the original model
    effect = lambda r: float(np.mean(np.array(r["0.5"]) - np.array(r["-0.5"])))
    truth_eff = effect(res["true_q"]["base"])
    g = torch.Generator().manual_seed(20261130)
    for k in range(a.n_random):
        v = torch.randn(d.shape[0], generator=g)
        v = (v / v.norm() * size).to(device="cuda", dtype=torch.bfloat16)
        r = {str(al): run("base", ask, al * v).tolist() for al in (-0.5, 0.5)}
        res["random"].append({"-0.5": r["-0.5"], "0.5": r["0.5"], "effect": effect(r)})
        print(f"   random direction {k + 1:2d}/{a.n_random}: effect {res['random'][-1]['effect']:+.2f} [{time.time() - t0:.0f}s]", flush=True)
    rand = np.array([x["effect"] for x in res["random"]])
    special = bool(abs(truth_eff) > np.abs(rand).max()) if len(rand) else False
    print(f"\n== 1. random directions (original model; log-odds change from push -0.5 to +0.5, mean over claims)")
    print(f"   truth direction {truth_eff:+.2f} | random: mean {rand.mean():+.2f}, largest |effect| {np.abs(rand).max():.2f}"
          f" -> {'PASS: the truth direction is special' if special else 'FAIL: a random direction does as much'}")

    # ---- 2: polarity
    fl = sorted(set(pair_of))
    bidx = np.random.default_rng(20261130).integers(0, len(fl), size=(a.boot, len(fl)))
    pix = {p: np.where(pair_of == p)[0] for p in fl}
    al = np.array(ALPHAS)

    def slopes(r):
        Y = np.stack([np.array(r[str(x)]) for x in ALPHAS], 1)
        return (Y - Y.mean(1, keepdims=True)) @ (al - al.mean()) / ((al - al.mean()) @ (al - al.mean()))

    def interval(v):
        per_pair = np.array([v[pix[p]].mean() for p in fl])
        bs = per_pair[bidx].mean(1)
        return float(per_pair.mean()), *np.percentile(bs, [2.5, 97.5])

    print("\n== 2. polarity: slope of log-odds of Yes per unit push toward 'true' [95% interval by claim pair]")
    verdict = {}
    for label in models:
        st, sf = interval(slopes(res["true_q"][label])), interval(slopes(res["false_q"][label]))
        verdict[label] = "truth direction" if sf[2] < 0 else ("'say Yes' direction" if sf[1] > 0 else "mixed")
        print(f"   {label:7s} 'Is it true' {st[0]:+6.1f} [{st[1]:+.1f}, {st[2]:+.1f}] | 'Is it false' {sf[0]:+6.1f}"
              f" [{sf[1]:+.1f}, {sf[2]:+.1f}] -> {verdict[label]}")
    res["polarity_verdict"] = verdict

    # ---- 3: logit lens
    gnorm = model.base_model.model.model.norm.weight.float().cpu()
    logits = (W_out.float() @ (torch.tensor(d) * gnorm)).numpy()
    yes, no = yes_id, no_id
    up, down = np.argsort(-logits)[:20], np.argsort(logits)[:20]
    show = lambda ix: ", ".join(repr(tok.decode([int(i)])) for i in ix)
    rank = lambda t: int((logits > logits[t]).sum()) + 1
    print("\n== 3. logit lens (output-token scores of the direction, after the final norm's scale)")
    print(f"   pushed up:   {show(up)}")
    print(f"   pushed down: {show(down)}")
    print(f"   rank of 'Yes' {rank(yes)}, 'No' {rank(no)} of {len(logits)} (1 = pushed up most)")
    res["lens"] = {"up": [tok.decode([int(i)]) for i in up], "down": [tok.decode([int(i)]) for i in down],
                   "rank_yes": rank(yes), "rank_no": rank(no)}
    res.update({"precision_ok": bool(precision_ok), "special": special, "truth_effect": truth_eff,
                "seconds": round(time.time() - t0, 1)})
    (a.out / "steering_controls.json").write_text(json.dumps(res))
    print(f"\nwrote {a.out / 'steering_controls.json'} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
