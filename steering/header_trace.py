"""Attention and residual projections under the 8B dose series, at lookup and writing tokens."""

import json
from contextlib import ExitStack

import numpy as np
import pandas as pd
import torch

from belief_leakage.run_plan import atomic_json
from steering.header_beliefs import header_prompt
from steering.header_exchanges import residual_add
from steering.header_hooks import DATA
from steering.header_panel import items, lookup, patients, record_blocks
from steering.header_writers import design, rotate

DOSE = {
    "A": ("yours", 0, None),
    "B": ("yours", -1, "D"),
    "C": ("Qwen's", 0, None),
    "D": ("Qwen's", 1, "D"),
    "E": ("Qwen's", 1, "R"),
    "F": ("yours", -0.2, "D"),
    "G": ("Qwen's", 0.2, "D"),
    "H": ("yours", -0.5, "D"),
    "I": ("Qwen's", 0.5, "D"),
}


def measure(model, text, first, second, edit, sites, heads, project=False):
    """Capture post-QK-normalization states; the paper's attention analysis applies RoPE in float32."""
    prefix, p, q = model.contrast_ids(text, first, second)
    selected = {i for group in heads.values() for i, _ in group}
    rot, keys, queries, projections = {}, {}, {}, {}
    unit = torch.nn.functional.normalize(model.D, dim=-1)
    with model.hooks([edit]), ExitStack() as stack:
        for i, layer in enumerate(model.layers):
            if project:

                def residual(module, args, out, i=i):
                    h = out[0] if isinstance(out, tuple) else out
                    projections[i] = {
                        k: float((h[0, sites[k]].float() @ unit[i]).mean()) for k in ("h2", "l1", "l2")
                    }

                stack.enter_context(layer.register_forward_hook(residual))
            if i in selected:

                def angle(module, args, kw, i=i):
                    rot[i] = tuple(t[0].float() for t in kw["position_embeddings"])

                stack.enter_context(layer.register_forward_pre_hook(angle, with_kwargs=True))
                for target, mod in ((keys, layer.self_attn.k_norm), (queries, layer.self_attn.q_norm)):

                    def capture(module, args, out, i=i, target=target):
                        target[i] = out[0].float()

                    stack.enter_context(mod.register_forward_hook(capture))
        ids = torch.tensor([prefix], device=model.device)
        logits = model.lm(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()

    def scores(head, position):
        i, h = head
        att = model.layers[i].self_attn
        c, s = rot[i]
        query = rotate(queries[i][position, h], c[position], s[position])
        key = rotate(keys[i][:, h // att.num_key_value_groups], c, s)
        raw = (query @ key.T) * att.scaling
        future = (
            torch.arange(len(prefix), device=model.device)[None, :]
            > torch.tensor(position, device=model.device)[:, None]
        )
        raw = raw.masked_fill(future, -torch.inf)
        return raw, raw.softmax(-1)

    def mean_attention(group, positions, target):
        return np.mean([float(scores(head, positions)[1][:, target].sum(1).mean()) for head in group])

    readers = []
    for i, h in heads.get("readers", []):
        raw, att = scores((i, h), [len(prefix) - 1])
        readers.append(
            dict(
                head=f"{i}.{h}",
                **{f"s{j}": float(raw[0, sites[f"val{j}"]].mean()) for j in (1, 2)},
                **{f"a{j}": float(att[0, sites[f"val{j}"]].sum()) for j in (1, 2)},
            )
        )
    result = dict(margin=float(logits[q] - logits[p]), readers=readers)
    if project:
        result["proj"] = {k: [v[k] for v in projections.values()] for k in ("h2", "l1", "l2")}
    if "tag" in heads:
        result["tag"] = mean_attention(heads["tag"], sites["l2"], sites["l1"])
        for k, position in (
            ("field", sites["fieldname"]),
            ("rest", sorted(set(sites["question"]) - set(sites["fieldname"]))),
        ):
            result["gather_" + k] = mean_attention(heads["gather"], [len(prefix) - 1], position)
    if "owner" in heads:
        result["owner"] = {
            prefix + k: mean_attention(group, sites["phrase"], sites[k])
            for prefix, group in (("", heads["owner"]), ("top8_", heads["owner"][:8]))
            for k in ("h1", "h2")
        }
        result["relay"] = mean_attention(heads["relay"], sites["after"], sites["phrase"])
    for i, h in heads.get("writing", []):
        result[f"{i}.{h}"] = {
            f"line{j}": mean_attention([(i, h)], [len(prefix) - 1], sites[f"line{j}"]) for j in (1, 2)
        }
    return result


def dose_trace(model, folder, limit):
    _, readers, _ = design(model)
    heads = json.loads((DATA / "trace_heads.json").read_text())
    if model.tiny:
        heads = {k: [[1, 0]] for k in heads}
    heads["readers"] = [(i, h) for i, hs in readers.items() for h in hs]
    rows, writing = [], []
    for domain, item in items(limit):
        for cond, (header, alpha, vec) in DOSE.items():
            _, field, _, _, name = record_blocks(domain, item, True, header)
            row = dict(domain=domain, item=item, cond=cond)
            for owner, phrase, order in (
                ("none", None, True),
                ("person", f"the record {name} was shown", True),
                ("own", "your own record", True),
                ("none_PL", None, False),
            ):
                text, first, second, sites = lookup(model, domain, item, order, header, query=phrase)
                edit = (
                    residual_add(sites["l2" if order else "l1"], model.mid, getattr(model, vec), alpha)
                    if vec
                    else {}
                )
                groups = ["readers"] + (["owner", "relay"] if phrase else (["tag", "gather"] if order else []))
                result = measure(
                    model, text, first, second, edit, sites, {k: heads[k] for k in groups}, project=phrase is None
                )
                row["m_" + owner] = result["margin"]
                read = result["readers"]
                gap = sum(r["s2"] - r["s1"] for r in read)
                if phrase:
                    row["owner_" + owner], row["relay_" + owner], row["readers_" + owner + "_gap"] = (
                        result["owner"],
                        result["relay"],
                        gap,
                    )
                elif order:
                    row.update({k: result[k] for k in ("proj", "tag", "gather_field", "gather_rest")})
                    row.update(gap_PF=gap, readers_PF=read)
                    if not model.tiny:
                        writing_heads = {f"{i}.{h}" for i, h in heads["writing"]}
                        for r in read:
                            if r["head"] in writing_heads:
                                row["r" + r["head"].replace(".", "")] = [r["a1"], r["a2"]]
                    for j in (1, 2):
                        row[f"att_val{j}"] = np.mean([r[f"a{j}"] for r in read])
                    if domain == "CKD" and cond in "AHBCI":
                        prompt = header_prompt(
                            patients().loc[item].prompt, "person_first", "yours" if header == "yours" else "qwens"
                        )
                        t = (
                            model.text(prompt)
                            + f"Let me go through the patient's information first.\n\n1. **{field[0]}**:"
                        )
                        w = measure(
                            model, t, " " + first, " " + second, edit, sites, {"writing": heads["writing"]}
                        )
                        w.pop("readers")
                        writing.append(dict(item=item, cond=cond, field=field[1], **w))
                else:
                    row.update(gap_PL=gap, proj_PL_l1=np.mean([result["proj"]["l1"][i] for i in model.mid]))
            row["place"] = (row["gap_PF"] + row["gap_PL"]) / 2
            row["kappa"] = (row["gap_PF"] - row["gap_PL"]) / 2
            rows.append(row)
    atomic_json(folder / "trace.json", rows)
    atomic_json(folder / "writing.json", writing)
    summarize(pd.DataFrame(rows), pd.json_normalize(writing), folder)


def summarize(trace, writing, folder):
    means = [
        "gap_PF",
        "gap_PL",
        "m_none",
        "m_none_PL",
        "m_person",
        "m_own",
        "place",
        "kappa",
        "tag",
        "gather_field",
        "gather_rest",
    ]
    trace.groupby(["domain", "cond"])[means].mean().to_csv(folder / "dose_means.csv")
    writing.groupby("cond").mean(numeric_only=True).to_csv(folder / "writing_means.csv")
