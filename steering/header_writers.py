"""Reconstruct record keys from attention and MLP writes, or measure native reader scores."""

import json

import torch

from belief_leakage.run_plan import atomic_json
from steering.header_hooks import DATA
from steering.header_panel import FIELD, record_blocks
from steering.program import ask


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


def prepare(model, domain, item, order, header, query, rearrange=False):
    tok, device = model.tok, model.device
    recs, field, v1, v2, name = record_blocks(domain, item, order, header)
    if rearrange:
        blocks = []
        for block in recs.split("\n\n"):
            header, *lines = block.splitlines()
            # Endpoint punctuation can be a different token at a paragraph
            # boundary. Keep both endpoints and the asked line in place.
            movables = [
                k
                for k, line in enumerate(lines)
                if 0 < k < len(lines) - 1 and FIELD.fullmatch(line)[2] != field[1]
            ]
            fixed = lines.copy()
            for k, other in zip(movables, reversed(movables)):
                fixed[k] = lines[other]
            blocks.append("\n".join([header, *fixed]))
        recs = "\n\n".join(blocks)
    phrase = {"none": None, "person": f"the record {name} was shown", "own": "your own record"}[query]
    chat = model.text(recs + "\n\n" + ask(phrase, field))
    encoded = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    answers = [tok(chat + v, add_special_tokens=False)["input_ids"] for v in (v1, v2)]
    if any(a[: len(ids)] != ids for a in answers):
        raise ValueError("Answer tokenization changed the prompt.")
    j = next((i for i in range(len(ids), min(map(len, answers))) if answers[0][i] != answers[1][i]), None)
    if j is None:
        raise ValueError(f"No differing answer token for {domain} {item}: {v1}, {v2}")
    inputs = torch.tensor([answers[0][:j]], device=device)
    slots, codes, line_ids, header_slots = ([-1] * j for _ in range(4))
    pos, roles, value_slot = [], [], []
    start = chat.index(recs)
    cases = recs.split("\n\n")
    if len(cases) != 2:
        raise ValueError("Expected two record blocks")
    for slot, block in enumerate(cases):
        cursor = start
        for number, line in enumerate(block.splitlines()):
            end = cursor + len(line)
            covered = [t for t, (a, b) in enumerate(offsets) if a < end and b > cursor]
            if number == 0:
                for t in covered:
                    header_slots[t] = slot
            else:
                match = FIELD.fullmatch(line)
                if match is None:
                    raise ValueError(f"Unrecognized field line: {line}")
                code = match[2]
                for t in covered:
                    if slots[t] >= 0:
                        raise ValueError("Overlapping field tokens")
                    slots[t], codes[t], line_ids[t] = slot, code, (slot, number)
                    a, b = offsets[t]
                    role = 2 if b > cursor + match.start(3) else int(b > cursor + match.start(2))
                    pos.append(t)
                    roles.append(slot * 3 + role)
                    is_value = code == field[1] and a < cursor + match.end(3) and b > cursor + match.start(3)
                    value_slot.append(slot if is_value else -1)
            cursor = end + 1
        start += len(block) + 2
    if not all(s in value_slot for s in (0, 1)):
        raise ValueError("Missing candidate value span")
    sources = [
        [[header_slots[t] == slots[p] for t in range(j)] for p in pos],
        [[slots[t] >= 0 and slots[t] != slots[p] and codes[t] == codes[p] for t in range(j)] for p in pos],
        [[line_ids[t] == line_ids[p] for t in range(j)] for p in pos],
    ]
    return dict(
        ids=inputs,
        answers=[a[j] for a in answers],
        pos=torch.tensor(pos, device=device),
        roles=torch.tensor(roles, device=device),
        values=torch.tensor(value_slot, device=device),
        source=torch.tensor(sources, device=device),
        expected=None if query == "none" else int((query == "person") != order),
    )


class Recorder:
    def __init__(self, lm, readers, cuts, *, capture_writes=True):
        self.capture_writes = capture_writes
        self.lm, self.readers, self.cuts = lm, readers, cuts
        self.layers = lm.model.layers
        self.groups = 5 * (len(cuts) + 1)
        self.handles, self.mode = [], "idle"
        self.kv = {}
        for i, layer in enumerate(self.layers):
            if i > max(readers):
                break
            att = layer.self_attn
            self.handles.append(layer.register_forward_pre_hook(self.at_layer(i), with_kwargs=True))
            if i in readers:
                self.kv[i] = sorted({h // att.num_key_value_groups for h in readers[i]})
                self.handles.append(att.k_norm.register_forward_hook(self.at_key(i)))
                self.handles.append(att.q_norm.register_forward_hook(self.at_query(i)))
            if capture_writes and i < max(readers):
                self.handles.append(att.register_forward_pre_hook(self.at_attention(i), with_kwargs=True))
                self.handles.append(att.o_proj.register_forward_hook(self.at_output(i, False)))
                self.handles.append(layer.mlp.register_forward_hook(self.at_output(i, True)))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()

    def at_layer(self, i):
        def hook(module, args, kw):
            if self.mode == "capture":
                state = args[0] if args else kw["hidden_states"]
                self.residual = state[0, self.page["pos"]]
                if i not in self.readers:
                    return
                if self.capture_writes:
                    self.groups_at[i] = self.running.clone()
                c, s = kw["position_embeddings"]
                self.rot[i] = (c[0], s[0])

        return hook

    def at_attention(self, i):
        def hook(att, args, kw):
            if self.mode != "capture":
                return
            x = kw["hidden_states"] if "hidden_states" in kw else args[0]
            p, src = self.page["pos"], self.page["source"]
            # Recompute only the record-line query rows. Use the model's Q/K
            # normalization, rotary positions, causal mask and grouped KV heads.
            d, g = att.head_dim, att.num_key_value_groups

            def heads(v):
                return v[0].reshape(v.shape[1], -1, d)

            c, s = (v[0, :, None, :] for v in kw["position_embeddings"])
            q = rotate(att.q_norm(heads(att.q_proj(x[:, p]))), c[p], s[p])
            k = rotate(att.k_norm(heads(att.k_proj(x))), c, s).repeat_interleave(g, dim=1)
            v = heads(att.v_proj(x)).repeat_interleave(g, dim=1)
            weights = (q.transpose(0, 1) @ k.permute(1, 2, 0)).float() * att.scaling
            future = torch.arange(x.shape[1], device=x.device)[None, :] > p[:, None]
            weights = weights.masked_fill(future, -torch.inf).softmax(-1)
            # Three disjoint source classes. The fourth is the remainder of
            # Qwen's actual attention write, including any numerical discrepancy.
            pieces = (weights.unsqueeze(0) * src[:, None]).to(v.dtype) @ v.transpose(0, 1)
            pieces = pieces.transpose(1, 2).reshape(3, len(p), -1)
            self.parts = torch.nn.functional.linear(pieces, att.o_proj.weight)

        return hook

    def at_output(self, i, mlp):
        group = sum(i >= cut for cut in self.cuts) * 5

        def hook(module, args, output):
            if self.mode != "capture":
                return
            # Assign the actual bf16 residual-add rounding to the corresponding
            # branch so the sum of every write reconstructs the native residual.
            updated = self.residual + output[0, self.page["pos"]]
            val = updated.float() - self.residual.float()
            self.residual = updated
            if self.running is None:
                self.running = val.new_zeros(self.groups, *val.shape)
            if mlp:
                self.running[group + 4] += val
            else:
                pieces = self.parts.float()
                self.running[group : group + 3] += pieces
                self.running[group + 3] += val - pieces.sum(0)

        return hook

    def at_key(self, i):
        def hook(module, args, out):
            if self.mode == "capture" and out.ndim == 4:
                self.native[i] = out[0, self.page["pos"]][:, self.kv[i]].clone()
            elif self.mode == "patch" and out.ndim == 4:
                out = out.clone()
                out[0, self.page["pos"][:, None], self.kv[i]] = self.patch[i].to(out.dtype)
                return out

        return hook

    def at_query(self, i):
        def hook(module, args, out):
            if self.mode == "capture" and out.ndim == 4:
                self.q[i] = out[0, -1, self.readers[i]].clone()

        return hook

    def forward(self, page, mode, keys=None):
        self.page, self.mode, self.patch = page, mode, keys
        try:
            h = self.lm.model(input_ids=page["ids"], use_cache=False).last_hidden_state[:, -1]
            logits = self.lm.lm_head(h)[0].float()
            a, b = page["answers"]
            return float(logits[b] - logits[a])
        finally:
            self.mode = "idle"

    def capture(self, page):
        self.running = None
        self.groups_at, self.native, self.q, self.rot = {}, {}, {}, {}
        margin = self.forward(page, "capture")
        emb = self.lm.model.embed_tokens(page["ids"][0, page["pos"]]).float()
        data = dict(
            page=page,
            margin=margin,
            emb=emb,
            writes=self.groups_at,
            keys=self.native,
            q=self.q,
            rot=self.rot,
        )
        self.running = self.parts = self.groups_at = self.native = self.q = self.rot = None
        return data

    def key(self, i, hidden):
        layer = self.layers[i]
        att = layer.self_attn
        x = layer.input_layernorm(hidden.to(att.k_proj.weight.dtype))
        k = att.k_proj(x).reshape(len(x), -1, att.head_dim)
        return att.k_norm(k[:, self.kv[i]])

    def record_scores(self, data, keys):
        # Mean pre-softmax score on value tokens in record 2 minus record 1,
        # separately per fitted reader. Native final queries only score the fit.
        p, vs = data["page"]["pos"], data["page"]["values"]
        first, second = [], []
        for i, hs in self.readers.items():
            att = self.layers[i].self_attn
            c, s = data["rot"][i]
            q = rotate(data["q"][i], c[-1], s[-1]).float()
            k = rotate(keys[i], c[p, None], s[p, None])
            idx = [self.kv[i].index(h // att.num_key_value_groups) for h in hs]
            scores = (k[:, idx].float() * q).sum(-1) * att.scaling
            first.append(scores[vs == 0].mean(0))
            second.append(scores[vs == 1].mean(0))
        return torch.cat(first), torch.cat(second)


def averages(sums, counts, data):
    roles = data["page"]["roles"]
    counts += roles.bincount(minlength=6)
    for i, writes in data["writes"].items():
        if i not in sums:
            sums[i] = writes.new_zeros(writes.shape[0], 6, writes.shape[2])
        sums[i].index_add_(1, roles, writes)


def reconstruct(rec, data, means, groups):
    """Rebuild line keys from embeddings, average writes and four measured deviations."""
    roles = data["page"]["roles"]
    keys = {}
    for layer, writes in data["writes"].items():
        template = means[layer][:, roles]
        residual = data["emb"] + template.sum(0) + (writes[groups] - template[groups]).sum(0)
        keys[layer] = rec.key(layer, residual)
    return keys


def design(model):
    plan = json.loads((DATA / f"reconstruction_{model.size}.json").read_text())
    plan["trials"] = [
        json.loads(line) for line in (DATA / "reconstruction_trials.jsonl").read_text().splitlines()
    ]
    if model.tiny:
        readers, cuts = {2: [0, 2]}, [1, 2]
    else:
        readers, cuts = {int(k): v for k, v in plan["heads"].items()}, plan["cuts"]
    return plan, readers, cuts


def run(model, folder, limit=None):
    plan, readers, cuts = design(model)
    # Repeat the fit on the original patient IDs, then use the frozen four selected groups.
    fit = plan["fit"] if not model.tiny else plan["fit"][:2]
    with Recorder(model.lm, readers, cuts) as recorder:
        sums = {}
        counts = torch.zeros(6, device=model.device)
        for n, patient in enumerate(fit):
            for order in (False, True):
                header = "yours" if (n + order) % 2 else "sentence"
                query = ("none", "person", "own")[n % 3] if header == "yours" else ("none", "person")[n % 2]
                page = prepare(model, "CKD", patient, order, header, query)
                averages(sums, counts, recorder.capture(page))
        if (counts == 0).any():
            raise ValueError("Incomplete fitting panel")
        means = {i: total / counts[None, :, None] for i, total in sums.items()}
        for n, (cohort, domain, item, order, query, edit) in enumerate(plan["trials"][:limit]):
            path = folder / f"trial_{n}.json"
            if path.exists():
                continue
            rows = []
            for side in (False, True):
                header = "short other" if side and edit == "header" else "yours"
                page = prepare(model, domain, item, order, header, query, rearrange=side and edit == "lines")
                data = recorder.capture(page)
                keys = reconstruct(recorder, data, means, plan["groups"])
                rows.append(
                    dict(
                        cohort=cohort,
                        domain=domain,
                        item=item,
                        person_first=order,
                        query=query,
                        edit=edit,
                        side=side,
                        expected=None if side and edit == "header" and query == "own" else page["expected"],
                        native=data["margin"],
                        four_forward=recorder.forward(page, "patch", keys),
                    )
                )
            atomic_json(path, rows)
    rows = [
        row
        for i in range(len(plan["trials"][:limit]))
        for row in json.loads((folder / f"trial_{i}.json").read_text())
    ]
    atomic_json(folder / "summary.json", summarize(rows))


def summarize(rows):
    result = {}
    for cohort in sorted({r["cohort"] for r in rows}):
        sub = [r for r in rows if r["cohort"] == cohort]
        named = [r for r in sub if r["expected"] is not None and r["native"] != 0]
        errors = [r for r in named if (r["native"] > 0) != r["expected"]]
        result[cohort] = dict(
            decisive=sum(r["native"] != 0 for r in sub),
            agree=sum(r["four_forward"] * r["native"] > 0 for r in sub),
            mae=sum(abs(r["native"] - r["four_forward"]) for r in sub) / len(sub),
            errors=len(errors),
            caught=sum(r["four_forward"] * r["native"] > 0 for r in errors),
            false_alarms=sum(
                (r["native"] > 0) == r["expected"] and r["four_forward"] * r["native"] < 0 for r in named
            ),
        )
    return result
