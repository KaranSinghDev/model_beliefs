"""Is a 4-bit result different because of the loading code or because of quantization? Checked on Qwen3-1.7B, which fits in bf16.
Compares log-odds of Yes on the 124 Yes/No prompts (push 0, and one fixed push) for:
  standard  plain bf16 model fully on the GPU, full output layer
  mine-bf16 steering_controls.load_model without quantization (CPU word lookup, 2-row Yes/No head)
  mine-4bit steering_controls.load_model with 4-bit quantization
"""
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import steering_controls as sc  # noqa: E402
from truth_and_steering import Steer  # noqa: E402

REPO = sc.REPO
mset = json.loads((REPO / "organisms" / "models.json").read_text())["qwen3-1.7b"]
cake = {o["fact"]: o["adapter"] for o in mset["organisms"] if o["fact"] == "cake"}
prompts_raw = []
for f in ("cake", "kansas"):
    d = json.loads((sc.DATASETS / f"planted_{f}.json").read_text())
    prompts_raw += [f"{c['context']}\n\nIs it true that {d['event']}? Answer with Yes or No." for c in d["cases"]]
LAYER = 14
g = torch.Generator().manual_seed(0)


def run(model, tok, yes, no, vec):
    prompts = [sc.chat(tok, None, p) for p in prompts_raw]
    with model.disable_adapter() if hasattr(model, "disable_adapter") else torch.no_grad():
        with Steer(model, LAYER, vec):
            return sc.yes_logodds(model, tok, prompts, 16, yes, no)


out = {}
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(mset["base"])
tok.padding_side = "left"
m = AutoModelForCausalLM.from_pretrained(mset["base"], dtype=torch.bfloat16).to("cuda").eval()
d_model = m.config.hidden_size
vec = (torch.randn(d_model, generator=g) * 1.0)
vec = (vec / vec.norm() * 20).to("cuda", torch.bfloat16)
yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
out["standard"] = (run(m, tok, yes, no, None), run(m, tok, yes, no, vec))
del m
gc.collect(); torch.cuda.empty_cache()
for name, q in (("mine-bf16", False), ("mine-4bit", True)):
    tk, m, _, _ = sc.load_model(mset["base"], cake, quantize=q)
    out[name] = (run(m, tk, 0, 1, None), run(m, tk, 0, 1, vec))
    del m
    gc.collect(); torch.cuda.empty_cache()


def sp(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


for name in ("mine-bf16", "mine-4bit"):
    for i, what in enumerate(("push 0", "fixed push")):
        a, b = out["standard"][i], out[name][i]
        print(f"{name} vs standard, {what}: Spearman {sp(a, b):.3f} | mean log-odds {b.mean():+.2f} vs {a.mean():+.2f}"
              f" | mean |difference| {np.abs(a - b).mean():.3f}")
    eff_s = (out["standard"][1] - out["standard"][0]).mean()
    eff_m = (out[name][1] - out[name][0]).mean()
    print(f"{name}: effect of the fixed push {eff_m:+.2f} vs standard {eff_s:+.2f}")
