"""bf16 rounding noise: the standard 1.7B model at batch size 1 vs 16 vs the stream engine, per prompt (push 0)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import steering_controls as sc
from stream_model import StreamModel
from truth_and_steering import chat
from transformers import AutoModelForCausalLM, AutoTokenizer
raw = []
for f in ("cake", "kansas"):
    d = json.loads((sc.DATASETS / f"planted_{f}.json").read_text())
    raw += [f"{c['context']}\n\nIs it true that {d['event']}? Answer with Yes or No." for c in d["cases"]]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B"); tok.padding_side = "left"
prompts = [chat(tok, None, p) for p in raw]
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16).to("cuda").eval()
yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
r = {f"standard bs{b}": sc.yes_logodds(m, tok, prompts, b, yes, no) for b in (1, 16)}
del m; torch.cuda.empty_cache()
s = StreamModel("Qwen/Qwen3-1.7B"); g = s.groups(prompts, False); hs, pe = s.prefix(g, 16)
r["stream"] = s.suffix_logodds(g, hs, pe, 16, [None])[0]
k = list(r)
for i in range(3):
    for j in range(i + 1, 3):
        a, b = r[k[i]], r[k[j]]
        print(f"{k[i]:12s} vs {k[j]:12s}: mean |difference| {np.abs(a - b).mean():.3f}, max {np.abs(a - b).max():.3f}, mean shift {(b - a).mean():+.3f}")
