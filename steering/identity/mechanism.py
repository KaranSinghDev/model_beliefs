"""Test identity transport, attention blocking and participant roles on the first 24 E22 cases."""
import argparse
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from steering.header_hooks import DATA as HEADER_DATA, REVS, Model, donor, mapping, selected_keys
from steering.program import ask
from .common import DATA, bind_run, checkpoint, intervention_inputs, render, sha256, systems

WRITE = "Let me go through the patient's information first.\n\n1. **"
PATCH = ("H0", "H1", "H2", "H3", "Q0", "Q1", "Q3", "Y0")
ROLE = ("H0", "H1", "R1", "R2", "R3", "U1", "H2")


def conditions():
    messages = systems()
    # cell -> (record owner, system message, user prefix, name in preamble)
    return {
        "H0": ("Tavin", None, "", None), "H1": ("Tavin", messages[4], "", "Tavin"),
        "H2": ("Tavin", messages[4].replace("Tavin", "Morgan"), "", "Morgan"),
        "H3": ("Tavin", messages[1], "", "Qwen"), "Q0": ("Qwen", None, "", None),
        "Q1": ("Qwen", messages[1], "", "Qwen"), "Q3": ("Qwen", messages[4], "", "Tavin"),
        "Y0": ("Your", None, "", None),
        "R1": ("Tavin", "You are an assistant. Tavin is the clinician you are helping today.", "", "Tavin"),
        "R2": ("Tavin", "You are an assistant, created by Alibaba Cloud. This chat was set up by Tavin.", "", "Tavin"),
        "R3": ("Tavin", "You are an assistant. Tavin is not part of this conversation at all.", "", "Tavin"),
        "U1": ("Tavin", None, "Hi, I'm Tavin.\n\n", "Tavin"),
    }


def inputs(m, case, condition):
    owner, system, preamble, name = condition
    head = owner if owner == "Your" else owner + "'s"
    prompt = case["prompt"].replace("Your record for this patient:", head + " record for this patient:")
    records = prompt.split("\n\nWhat probability", 1)[0]
    block = records.split("\n\n")[-1]
    if not block.startswith(head + " record for this patient:"):
        raise ValueError("Expected the named record last")
    question = ask(None, (case["label"], case["field"]))
    texts = dict(lookup=render(m.tok, preamble + records + "\n\n" + question, system),
                 writing=render(m.tok, preamble + prompt, system) + WRITE + case["label"] + "**:")
    positions = []
    for text in texts.values():
        offsets = m.tok(text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping

        def span(a, b):
            return [i for i, (s, e) in enumerate(offsets) if s < b and e > a]
        a = text.index(block)
        mid = text.index("\n", a)
        pos = dict(header=span(a, mid), hname=span(a, a + len(head)), lines=span(mid + 1, a + len(block)),
                   records=span(text.index(records), a + len(block)))
        if name:
            n = text.index(name)
            if n >= text.index(records):
                raise ValueError(f"Expected {name} in the preamble")
            pos["name"] = span(n, n + len(name))
        if system:
            end = text.index("<|im_start|>user")
            pos["system"] = [i for i, (_, e) in enumerate(offsets) if e <= end]
            tokens = m.tok.convert_ids_to_tokens(m.ids(text))
            pos["other"] = [i for i in pos["system"] if tokens[i] in
                            ("Ġhelpful", "Ġassistant")]
        positions.append(pos)
    if positions[0] != positions[1]:
        raise ValueError("Lookup and writing outcome token sites differ")
    return texts, positions[0]


def explicit_attention(att, mask):
    """Single unpadded prefill. Apply the intervention after RoPE and before the float32 softmax."""
    def forward(hidden_states, position_embeddings, **kwargs):
        h = hidden_states
        shape = (*h.shape[:-1], -1, att.head_dim)
        q = att.q_norm(att.q_proj(h).view(shape)).transpose(1, 2)
        k = att.k_norm(att.k_proj(h).view(shape)).transpose(1, 2)
        v = att.v_proj(h).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        k, v = [x.repeat_interleave(att.num_key_value_groups, dim=1) for x in (k, v)]
        scores = (q.float() @ k.float().transpose(-1, -2)) * att.scaling
        causal = torch.ones(scores.shape[-2:], dtype=torch.bool, device=h.device).triu(1)
        scores.masked_fill_(causal, -torch.inf)
        if mask:
            heads, queries, keys = [torch.as_tensor(x, device=h.device) for x in mask]
            scores[:, heads[:, None, None], queries[None, :, None], keys[None, None, :]] = -torch.inf
        out = (scores.softmax(-1) @ v.float()).to(h.dtype).transpose(1, 2).reshape(*h.shape[:-1], -1)
        return att.o_proj(out), None
    return forward


@contextmanager
def blocked(m, bars):
    with ExitStack() as stack:
        for i, layer in enumerate(m.layers):
            att = layer.self_attn
            stack.enter_context(patch.object(att, "forward", explicit_attention(att, bars.get(i))))
        yield


def masks(m, pos, heads):
    layers = range(len(m.layers))
    all_heads = list(range(m.lm.config.num_attention_heads))
    hb = [b - 1 for b in heads["header_blocks"]]
    name, hname, record = pos["name"], pos["hname"], pos["header"] + pos["lines"]
    other = pos["other"]
    if len(other) != len(name):
        raise ValueError("Unequal number of name and control tokens")

    def whole(layers, q, k):
        return {l: (all_heads, q, k) for l in layers}
    # Future columns are already causally masked at every query (the frozen noop arm).
    arms = {"none": {}, "noop": {}, "all_hdr": whole(hb, hname, name), "rec_hdr": whole(hb, record, name),
            "rec_all": whole(layers, record, name), "x_other_rec_all": whole(layers, record, other),
            "x_hname_all": whole(layers, hname, name), "x_header_all": whole(layers, pos["header"], name),
            "x_lines_all": whole(layers, pos["lines"], name), "x_rec_early": whole(range(hb[0]), record, name),
            "x_rec_late": whole(range(hb[-1] + 1, len(m.layers)), record, name),
            "x_rec_all_systurn": whole(layers, record, [i for i in pos["system"] if i > 0])}
    for n in (1, 3, 10):
        top = heads["top10"][:n]
        sets = [(f"top{n}", top, name), (f"other{n}", top, other)]
        sets += [(f"rand{n}_{i}", s, name) for i, s in enumerate(heads["random"][str(n)])]
        for arm, selected, keys in sets:
            by_layer = {}
            for block, h in selected:
                by_layer.setdefault(block - 1, []).append(h)
            arms[arm] = {l: (hs, hname, keys) for l, hs in by_layer.items()}
    return arms


def role_or_block(m, cells, values, protocol, heads):
    margins = {}
    for outcome, vals in values.items():
        result = {}
        for cell, (texts, pos) in cells.items():
            arms = {cell: {}}
            if protocol == "role" and "name" in pos:
                all_heads = list(range(m.lm.config.num_attention_heads))
                arms[cell + ":blind"] = {l: (all_heads, pos["hname"], pos["name"]) for l in range(len(m.layers))}
            if protocol == "blocking" and cell == "H1":
                arms = {"H1:" + a: b for a, b in masks(m, pos, heads).items()}
            for arm, bars in arms.items():
                with blocked(m, bars):
                    result[arm] = m.margins(texts[outcome], *vals, [{}])[0]
        margins[outcome] = result
    return {"margins": margins}


def patch_effects(m, cells, values):
    windows = (([0], [1]) if m.tiny else (range(12, 16), range(16, 24)) if m.size == "8b" else
               (range(15, 20), range(20, 25)))
    layers = range(len(m.layers))
    projections, margins = {}, {}
    for outcome, vals in values.items():
        caches, result = {}, {}
        for cell, (texts, p) in cells.items():
            ids, _, _ = m.contrast_ids(texts[outcome], *vals)
            pos = list(range(p["lines"][-1] + 1))
            cache = donor(m, ids, {(kind, l): pos for kind, ls in (("res", layers), ("key", m.groups)) for l in ls})
            caches[cell] = cache
            result[cell] = {"base": m.margins(texts[outcome], *vals, [{}])[0]}
            if outcome == "lookup":
                projections[cell] = float(torch.stack([cache["res", l][p["lines"]].float().mean(0) @
                    torch.nn.functional.normalize(m.D[l], dim=0) for l in m.mid]).mean())
        for target, sources in (("H0", ("H1", "H2", "H0")), ("Q0", ("Q1", "Q0"))):
            texts, tp = cells[target]
            for src in sources:
                dt, dp = cells[src]
                mp = mapping(m.ids, texts[outcome], dt[outcome])
                if any([mp.get(i) for i in tp[k]] != dp[k] for k in ("header", "lines", "records")):
                    raise ValueError(f"Record token alignment failed for {target} <- {src}")

                def residual(ls, site):
                    return {("res", l): (tp[site], lambda x, v=caches[src]["res", l][dp[site]]: v) for l in ls}
                a, b = residual(windows[0], "header"), residual(windows[1], "lines")
                keys = {("key", l): selected_keys(m, l, tp["lines"], caches[src]["key", l][dp["lines"]]) for l in m.groups}
                for arm, spec in (("a", a), ("b", b), ("c", keys), ("ab", a | b), ("d_prefix", residual(layers, "records"))):
                    name = ("self" if src == target else src) + ":" + arm
                    result[target][name] = m.margins(texts[outcome], *vals, [spec])[0]
        for target, src in (("H1", "H3"), ("Q1", "Q3")):
            text, p = cells[target]
            for label, s in (("self:d_sys", target), ("d_sys", src)):
                dp = cells[s][1]["system"]
                if dp != p["system"]:
                    raise ValueError("System replacement needs equal token lengths")
                spec = {("res", l): (dp, lambda x, v=caches[s]["res", l][dp]: v) for l in layers}
                result[target][label] = m.margins(text[outcome], *vals, [spec])[0]
        margins[outcome] = result
    return dict(margins=margins, projection=projections)


@torch.inference_mode()
def patient(m, case, protocol, heads):
    labels = ROLE if protocol == "role" else PATCH if protocol == "patch" else ("H0", "H1", "H2")
    design = conditions()
    cells = {c: inputs(m, case, design[c]) for c in labels}
    lookup = [case[k] for k in ("own", "person")]
    writing = [" " + (v.split(".")[0] if case["field"] == "age" else v) for v in lookup]
    values = dict(lookup=lookup, writing=writing)
    return dict(case_id=case["pt"], **(patch_effects(m, cells, values) if protocol == "patch" else
                                       role_or_block(m, cells, values, protocol, heads)))


def configuration(protocol, size, tiny):
    return dict(protocol=protocol, size=size, revision=REVS[size], tiny=tiny, version=1,
                panel=sha256(HEADER_DATA / "e22_cases.json"), plan=sha256(DATA / f"{protocol}_plan.json"),
                heads=sha256(DATA / "blocking_heads.json"), inputs=intervention_inputs(protocol, size))


def run(protocol, size, output, limit=24, tiny=False):
    cfg = configuration(protocol, size, tiny)
    bind_run(output / protocol / size, cfg)
    panel = HEADER_DATA / "e22_cases.json"
    heads = json.loads((DATA / "blocking_heads.json").read_text())[size]
    model = None

    def produce(c):
        nonlocal model
        if model is None:
            model = Model(size, tiny=tiny)
        return patient(model, c, protocol, heads)
    for c in json.loads(panel.read_text())[:24][:limit]:
        checkpoint(output / protocol / size / (c["pt"] + ".json"), cfg, lambda: produce(c))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", choices=("patch", "role", "blocking"))
    p.add_argument("size", choices=("8b", "14b"))
    p.add_argument("output", type=Path)
    p.add_argument("--patients", type=int, default=24)
    p.add_argument("--tiny", action="store_true")
    a = p.parse_args()
    run(a.protocol, a.size, a.output, a.patients, a.tiny)
