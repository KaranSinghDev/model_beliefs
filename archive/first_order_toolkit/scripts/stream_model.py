"""Run a Qwen3 model at full precision (bf16) on a small GPU by streaming it layer by layer.

All prompts of a condition are pushed through one decoder layer before the next layer is loaded, so each layer is
read once per condition chunk instead of once per batch. Prompts are grouped by token length, so there is no padding
and the standard causal mask applies (attention_mask=None). Steering adds a vector to the output of layer L-1, i.e. to
hidden_states[L], at every position, exactly like truth_and_steering.Steer; everything before layer L is shared by all
steering conditions, so it is computed once.
"""
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open


class StreamModel:
    def __init__(self, path, device="cuda:0"):
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoTokenizer
        from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding
        p = Path(path) if Path(path).exists() else Path(snapshot_download(path, local_files_only=True))
        self.cfg = cfg = AutoConfig.from_pretrained(p)
        cfg._attn_implementation = "sdpa"
        assert all(t == "full_attention" for t in getattr(cfg, "layer_types", ["full_attention"])), "sliding layers"
        self.dev, self.n = device, cfg.num_hidden_layers
        self.tok = AutoTokenizer.from_pretrained(p)
        wmap = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
        self.handles = {s: safe_open(str(p / s), framework="pt") for s in set(wmap.values())}
        self.wmap = wmap
        self.embed = self.get("model.embed_tokens.weight").to(torch.bfloat16)  # CPU
        self.W_out = self.get("lm_head.weight") if "lm_head.weight" in wmap else self.embed  # tied for small models
        self.norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(device, torch.bfloat16)
        self.norm.weight.data.copy_(self.get("model.norm.weight"))
        self.rot = Qwen3RotaryEmbedding(cfg).to(device)
        self.layer = Qwen3DecoderLayer(cfg, 0).to(device, torch.bfloat16).eval()
        self.loaded = None
        self.yes = self.tok.encode("Yes", add_special_tokens=False)[0]
        self.no = self.tok.encode("No", add_special_tokens=False)[0]
        self.head = self.W_out[[self.yes, self.no]].to(device, torch.bfloat16)  # [2, d]

    def get(self, key):
        return self.handles[self.wmap[key]].get_tensor(key)

    def load_layer(self, i):
        if self.loaded == i:
            return
        pre = f"model.layers.{i}."
        sd = {k[len(pre):]: self.get(k) for k in self.wmap if k.startswith(pre)}
        self.layer.load_state_dict(sd, strict=True)
        self.loaded = i

    def groups(self, texts, add_special_tokens):
        """{length: (indices, ids [n, L])} with no padding."""
        enc = [self.tok(t, add_special_tokens=add_special_tokens)["input_ids"] for t in texts]
        g = defaultdict(list)
        for i, ids in enumerate(enc):
            g[len(ids)].append(i)
        return {L: (ix, torch.tensor([enc[i] for i in ix])) for L, ix in g.items()}

    @torch.no_grad()
    def prefix(self, groups, upto):
        """Hidden states after layers 0..upto-1 (= hidden_states[upto]) per group, on the GPU, plus rotary tables."""
        hs = {L: torch.nn.functional.embedding(ids, self.embed).to(self.dev) for L, (ix, ids) in groups.items()}
        pe = {}
        for L in groups:
            pos = torch.arange(L, device=self.dev).unsqueeze(0)
            pe[L] = (pos, self.rot(hs[L], pos))
        t = time.time()
        for i in range(upto):
            self.load_layer(i)
            if os.environ.get("STREAM_VERBOSE") and i % 7 == 0:
                print(f"      prefix layer {i}/{upto} [{time.time() - t:.0f}s] groups {len(hs)}", flush=True)
            for L in hs:
                hs[L] = self.layer(hs[L], position_ids=pe[L][0], position_embeddings=pe[L][1])
        return hs, pe

    @torch.no_grad()
    def suffix_logodds(self, groups, hs, pe, start, vecs, chunk=8):
        """For each steering vector (None = no push): add it to hs (= hidden_states[start]), run layers start..n-1,
        and return logit(Yes) - logit(No) at the last token, per prompt, in input order."""
        n_prompts = sum(len(ix) for ix, _ in groups.values())
        out = []
        for c0 in range(0, len(vecs), chunk):
            vs = vecs[c0:c0 + chunk]
            st = [{L: (h + v if v is not None else h.clone()) for L, h in hs.items()} for v in vs]
            t = time.time()
            for i in range(start, self.n):
                self.load_layer(i)
                if os.environ.get("STREAM_VERBOSE") and i % 5 == 0:
                    print(f"      suffix chunk {c0} layer {i} [{time.time() - t:.0f}s]", flush=True)
                for s in st:
                    for L in s:
                        s[L] = self.layer(s[L], position_ids=pe[L][0], position_embeddings=pe[L][1])
            for s in st:
                res = torch.empty(n_prompts)
                for L, (ix, _) in groups.items():
                    lg = self.norm(s[L][:, -1]) @ self.head.T
                    res[ix] = (lg[:, 0] - lg[:, 1]).float().cpu()
                out.append(res.numpy())
            del st
            torch.cuda.empty_cache()
        return out

    @torch.no_grad()
    def last_token_state(self, texts, layer, add_special_tokens=True):
        """hidden_states[layer] at the last token of each text, float32 numpy [n, d]."""
        groups = self.groups(texts, add_special_tokens)
        hs, _ = self.prefix(groups, layer)
        out = torch.empty(len(texts), self.cfg.hidden_size)
        for L, (ix, _) in groups.items():
            out[ix] = hs[L][:, -1].float().cpu()
        return out.numpy()
