#!/usr/bin/env python3
"""Bake a LoRA adapter into a copy of the base model: W_merged = W + (alpha / r) * B @ A, computed in float32 and saved
in bf16, one shard at a time (fits in 11 GB RAM). Writes a normal Hugging Face model folder.

  python scripts/merge_lora.py BASE_REPO ADAPTER_REPO OUT_DIR
  e.g. python scripts/merge_lora.py Qwen/Qwen3-8B \
    stewy33/Qwen3-8B-cond_tag_ptonly_mixed_original_augmented_direct_egregious_cake_bake-27c26c63 data/merged/Qwen3-8B+cake
"""
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

base_repo, adapter_repo, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
t0 = time.time()
base = Path(snapshot_download(base_repo, local_files_only=True))
ad = Path(snapshot_download(adapter_repo, local_files_only=True))
cfg = json.loads((ad / "adapter_config.json").read_text())
assert not cfg.get("use_rslora") and not cfg.get("use_dora") and not cfg.get("fan_in_fan_out")
scale = cfg["lora_alpha"] / cfg["r"]
lora = {}
with safe_open(str(ad / "adapter_model.safetensors"), "pt") as h:
    for k in h.keys():
        lora[k] = h.get_tensor(k)
# base_model.model.model.layers.0.mlp.down_proj.lora_A.weight -> model.layers.0.mlp.down_proj.weight
pairs = {}
for k in lora:
    if ".lora_A." in k:
        target = k.replace("base_model.model.", "", 1).replace(".lora_A.weight", ".weight")
        pairs[target] = (k, k.replace(".lora_A.", ".lora_B."))
out.mkdir(parents=True, exist_ok=True)
index = json.loads((base / "model.safetensors.index.json").read_text())
done = 0
for shard in sorted(set(index["weight_map"].values())):
    tensors = {}
    with safe_open(str(base / shard), "pt") as h:
        for k in h.keys():
            w = h.get_tensor(k)
            if k in pairs:
                a, b = lora[pairs[k][0]].float(), lora[pairs[k][1]].float()
                w = (w.float() + scale * (b @ a)).to(w.dtype)
                done += 1
            tensors[k] = w
    save_file(tensors, str(out / shard), metadata={"format": "pt"})
    print(f"  {shard}: {len(tensors)} tensors [{time.time() - t0:.0f}s]", flush=True)
    del tensors
for f in base.iterdir():
    if not f.name.endswith(".safetensors"):
        shutil.copy(f, out / f.name)
assert done == len(pairs), (done, len(pairs))
(out / "merged_from.json").write_text(json.dumps({"base": base_repo, "adapter": adapter_repo, "scale": scale,
                                                  "merged_matrices": done}, indent=2))
print(f"merged {done} matrices into {out} in {time.time() - t0:.0f}s")
