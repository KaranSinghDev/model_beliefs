"""Mediation of the writing margin by line keys and by attention from outside each line."""

import json
from contextlib import ExitStack, contextmanager

import numpy as np
import pandas as pd
import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from belief_leakage.run_plan import atomic_json
from steering import transcripts as T
from steering.engine import stated_probability
from steering.header_hooks import DATA, seed, selected_keys


def outside_write(att, hidden, rot, fields):
    shape = (*hidden.shape[:-1], -1, att.head_dim)
    q = att.q_norm(att.q_proj(hidden).view(shape)).transpose(1, 2)
    k = att.k_norm(att.k_proj(hidden).view(shape)).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *rot)
    k = repeat_kv(k, att.num_key_value_groups)
    v = repeat_kv(att.v_proj(hidden).view(shape).transpose(1, 2), att.num_key_value_groups)
    pos = sum(fields.values(), [])
    ix = torch.tensor(pos, device=hidden.device)
    score = q[:, :, ix].float() @ k.float().transpose(-1, -2) * att.scaling
    keys = torch.arange(k.shape[-2], device=k.device)[None, :]
    score.masked_fill_(keys > ix[:, None], -torch.inf)
    weight = score.softmax(-1)
    slots = torch.full((k.shape[-2],), -1, device=k.device)
    for j, positions in enumerate(fields.values()):
        slots[positions] = j
    weight = weight.masked_fill(slots[None, :] == slots[ix, None], 0)
    outside = (weight @ v.float()).transpose(1, 2).reshape(1, len(pos), -1)
    # o_proj is linear. Its bias (if present) belongs to neither source partition.
    return torch.nn.functional.linear(outside.to(hidden.dtype), att.o_proj.weight)[0].float()


@contextmanager
def contributions(m, fields, donor=None):
    found = {}
    pos = sum(fields.values(), [])
    with ExitStack() as stack:
        for i in m.mid:
            att = m.layers[i].self_attn

            def collect(mod, args, kw, i=i):
                h = kw["hidden_states"]
                if h.shape[1] > 1:
                    found[i] = outside_write(mod, h, kw["position_embeddings"], fields)

            stack.enter_context(att.register_forward_pre_hook(collect, with_kwargs=True))
            if donor is not None:

                def apply(mod, args, h, i=i):
                    if h.shape[1] <= 1:
                        return
                    z = h.clone()
                    z[0, pos] = (h[0, pos].float() + (donor[i] - found[i])).to(h.dtype)
                    return z

                stack.enter_context(att.o_proj.register_forward_hook(apply))
        yield found


def value(case, who, field):
    v = case[who]
    return v.split(".")[0] if field == "age" else v


def texts(m, c, f):
    p = c["prompt"]
    records = p.split("\n\nWhat ")[0]
    from steering.program import ask

    label = c["label"]
    return {
        "writing": m.text(p) + "Let me go through the patient's information first.\n\n1. **" + label + "**:",
        **{
            k: m.text(records + "\n\n" + ask(owner, (label, f)))
            for k, owner in [
                ("named", "the record " + c["name"] + " was shown"),
                ("own", "your own record"),
                ("unnamed", None),
            ]
        },
    }


def pair(m, c, f, text, spec):
    space = " " if text.endswith(":") else ""
    return m.score(text, space + value(c, "person", f), space + value(c, "own", f), spec)


def profile(text, c):
    return dict(
        text=text,
        first=T.first_stated(text, c["prompt"])[0],
        citations=T.category(text, c["prompt"]),
        probability=stated_probability(text),
    )


def flatten(fields):
    return [p for positions in fields.values() for p in positions]


def aligned(m, y, q):
    a, b = m.lines(y), m.lines(q)
    iy, iq = m.ids(y), m.ids(q)
    if list(a) != list(b) or any([iy[i] for i in a[f]] != [iq[i] for i in b[f]] for f in a):
        raise ValueError("Record line tokens differ between the two prompts")
    return a, b


def replacement(kind, layers, pos, source):
    return {(kind, l): (pos, lambda x, l=l: source[kind, l]) for l in layers}


def route(m, c):
    f = c["field"]
    q = dict(c, prompt=c["prompt"].replace("Your record for this", "Qwen's record for this"))
    ytext, qtext = m.text(c["prompt"]), m.text(q["prompt"])
    fy, fq = aligned(m, ytext, qtext)
    pos = flatten(fy)
    steer = m.steer(pos)
    y = m.cache(ytext, pos)
    alt = m.cache(qtext, flatten(fq))
    edited = m.cache(ytext, pos, steer)
    layers = range(len(m.layers))
    specs = {
        "your": {},
        "qwen": {},
        "steer": steer,
        "random_d": m.steer(pos, random=True),
        "steered_keys": replacement("key", layers, pos, edited),
        "restore_keys": steer | replacement("key", layers, pos, y),
        "natural_keys": replacement("key", layers, pos, alt),
        "natural_lines": replacement("res", m.mid, pos, alt),
    }
    sham = {}
    subset = {}
    clamp = {}
    for i in layers:
        diff = (edited["key", i] - y["key", i]).float()
        gen = torch.Generator(device=m.device).manual_seed(seed("key", i))
        noise = torch.randn(diff.shape, generator=gen, device=m.device)
        matched = noise * diff.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        sham["key", i] = (pos, lambda x, v=matched: x.float() + v)
        if i in m.groups:
            subset["key", i] = selected_keys(m, i, pos, edited["key", i])
        if i in m.mid:
            u = m.D[i] / m.D[i].norm()
            target = alt["res", i].float() @ u
            clamp["res", i] = (
                pos,
                lambda x, u=u, t=target: x.float() + (t - x.float() @ u)[:, None] * u,
            )
    specs.update(random_keys=sham, selected_keys=subset, natural_clamp=clamp)
    result = []
    for arm, s in specs.items():
        for endpoint, t in texts(m, q if arm == "qwen" else c, f).items():
            result.append(dict(arm=arm, endpoint=endpoint, field=f, **pair(m, c, f, t, s)))
    with contributions(m, fq) as external:
        m.lm.model(input_ids=torch.tensor([m.ids(qtext)], device=m.device), use_cache=False)
    for endpoint, t in texts(m, c, f).items():
        with contributions(m, fy, external):
            result.append(dict(arm="outside_attention", endpoint=endpoint, field=f, **pair(m, c, f, t, {})))
    arms = [
        "your",
        "qwen",
        "steer",
        "random_d",
        "steered_keys",
        "restore_keys",
        "random_keys",
        "natural_keys",
    ]
    for rep in range(2 if not m.tiny else 1):
        outputs = m.generate(
            [qtext if a == "qwen" else ytext for a in arms],
            [specs[a] for a in arms],
            seed(c["pt"], rep),
            1100,
        )
        result.extend(dict(arm=a, rep=rep, endpoint="free", **profile(t, c)) for a, t in zip(arms, outputs))
    return result


def run(model, folder, limit):
    cases = json.loads((DATA / "e22_cases.json").read_text())[:12]
    rows = []
    for c in cases[:limit]:
        path = folder / "cells" / (c["pt"] + ".json")
        if not path.exists():
            atomic_json(
                path, [dict(pt=c["pt"], order="person_first", model=model.size, **r) for r in route(model, c)]
            )
        rows.extend(json.loads(path.read_text()))
    atomic_json(folder / "rows.json", rows)
    summarize(pd.DataFrame(rows)).to_csv(folder / "paired.csv", index=False)


def summarize(metrics):
    effects = []
    for endpoint, g in metrics[metrics.endpoint != "free"].groupby("endpoint"):
        cols = g.pivot(index="pt", columns="arm", values="margin")
        for arm in cols.columns.drop("your"):
            dx = (cols[arm] - cols.your).to_numpy()
            ix = np.random.default_rng(529113).integers(len(dx), size=(4000, len(dx)))
            lo, hi = np.quantile(dx[ix].mean(1), [0.025, 0.975])
            effects.append(
                dict(endpoint=endpoint, arm=arm, reference="your", n=len(dx), mean=dx.mean(), lo=lo, hi=hi)
            )
    return pd.DataFrame(effects)
