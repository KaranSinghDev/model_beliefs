"""Fit token-class reader formulas and test successive replacements of the lookup circuit."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from steering import circuit, head_tables, program, prompts
from steering.results import read_rows, write_rows
from steering.run import held_out_patients
from steering.prompts import pointer_tokens


def classes(lay: prompts.Layout, n: int, asked: str, code: str, ptr: dict, fine: dict | None = None) -> list[str]:
    """The class of each of the first ``n`` tokens for a lookup about ``code`` in ``asked``'s record. ``fine``:
    position -> class for the tokens outside the records (the question's parts, each template token, the first
    token), in place of the three coarse classes."""
    out = ["other"] * n
    for t in lay.question:
        if t < n:
            out[t] = "question"
    for t in range(min(lay.tail), n):
        out[t] = "template"
    for t, c in (fine or {}).items():
        if t < n:
            out[t] = c
    for b in lay.blocks:
        rec = "asked record" if b.owner == asked else "other record"
        for t in b.header:
            out[t] = f"{rec}: header"
        for t in b.extra:
            out[t] = f"{rec}: end marker"
        for c, line in b.lines.items():
            fld = "asked field" if c == code else "another field"
            for role in prompts.TOKROLES:
                for t in getattr(line, role):
                    out[t] = f"{rec}: {fld}: {'value' if role == 'val' else 'name' if role == 'name' else 'line end'}"
        out[ptr[b.owner]] = f"{rec}: asked field: the value token"
    return out


def fine_classes(pair: dict, query: str) -> dict:
    """The tokens outside the records by what they are: the first token, the rest of the chat prefix, the question
    before the phrase, the phrase, the question's parts after it, and each template token by its index."""
    one = pair["queries"][query]
    lay, cut, n = one["lay"], one["cut"], len(one["ids"]) - 1
    first = min(t for b in lay.blocks for t in b.header)
    out = {0: "first token"} | {t: "chat prefix" for t in range(1, first)}
    out |= {t: "question: before the phrase" for t in range(pair["n_ctx"], pair["start"])}
    out |= {t: "question: the phrase" for t in range(pair["start"], cut)}
    for g, name in (("pre", "question: after the phrase"), ("field", "question: the field's name"), ("post", "question: the rest")):
        out |= {cut + j: name for j in pair["groups"][g]}
    tail0 = cut + pair["groups"]["tail"][0] if pair["groups"]["tail"] else n
    out |= {t: f"template token {t - tail0}" for t in range(tail0, n)}
    return out


def cached_values(engine, state, layers) -> dict:
    """layer -> the value vectors of every cached token, [value heads, tokens, head dim] (one row in the state)."""
    return {l: state.cache[l][1][0].float() for l in layers}


class Formula:
    """Per reader head: the attention each token class gets; and the value tables. ``by``: the lookup's variables
    the weights depend on (none, or the asked record's place and the field); ``log``: weights averaged on the log
    scale per token (a score per class, normalised by the softmax over the prompt's tokens) instead of as shares."""

    SLOTS = 8192

    def __init__(self, heads, n_rep: int, by: bool = False, log: bool = False):
        self.heads, self.n_rep, self.by, self.log = [tuple(h) for h in heads], n_rep, by, log
        self.layers = sorted({l for l, _ in self.heads})
        self.mass, self.count = {}, {}                # condition -> class -> summed attention (or log attention) [heads]
        self.slot, self.cslot = {}, {}                # token id / class -> row of the tables
        self.tok_sum, self.cls_sum, self.tok_n, self.cls_n = {}, {}, None, None

    @staticmethod
    def in_line(c: str) -> bool:
        return "field" in c

    def add(self, torch, att, cls: list[str], ids: list[int], V: dict, cond=()) -> None:
        """``att``: [heads, tokens] from the answer token; ``V``: the cached values (the answer token excluded)."""
        dev = att.device
        if V is not None and self.tok_n is None:
            some = V[self.layers[0]]
            self.tok_n, self.cls_n = torch.zeros(self.SLOTS, device=dev), torch.zeros(256, device=dev)
            for l in self.layers:
                self.tok_sum[l] = torch.zeros((self.SLOTS, *some.shape[::2]), device=dev)
                self.cls_sum[l] = torch.zeros((256, *some.shape[::2]), device=dev)
        ci = torch.tensor([self.cslot.setdefault(c, len(self.cslot)) for c in cls], device=dev)
        for key in {(), cond if self.by else ()}:
            self.count[key] = self.count.get(key, 0) + 1
            m = self.mass.setdefault(key, {})
            for c in set(cls):
                part = att[:, ci == self.cslot[c]].double()
                got = part.clamp_min(1e-6).log().mean(-1) if self.log else part.sum(-1)
                m[c] = m.get(c, [0, 0])
                m[c] = [m[c][0] + got.cpu(), m[c][1] + 1]
        if V is None:
            return
        lines = [i for i, c in enumerate(cls) if self.in_line(c)]
        ti = torch.tensor([self.slot.setdefault(ids[i], len(self.slot)) for i in lines], device=dev)
        li = torch.tensor(lines, device=dev)
        self.cls_n.index_add_(0, ci, torch.ones(len(cls), device=dev))
        self.tok_n.index_add_(0, ti, torch.ones(len(lines), device=dev))
        for l in self.layers:
            v = V[l].transpose(0, 1)                    # [tokens, value heads, head dim]
            self.cls_sum[l].index_add_(0, ci, v)
            self.tok_sum[l].index_add_(0, ti, v[li])

    def attention(self, torch, cls: list[str], device, cond=()):
        """[heads, tokens]: each class's fitted share split equally over its tokens here (or, on the log scale, each
        token's fitted score), renormalised over the prompt's tokens."""
        key = cond if self.by and self.count.get(cond, 0) >= 4 else ()
        m, n = self.mass[key], {c: cls.count(c) for c in set(cls)}
        zero = torch.zeros(len(self.heads), dtype=torch.float64)
        if self.log:
            w = torch.stack([(m[c][0] / m[c][1]).exp() if c in m else zero for c in cls], 1)
        else:
            w = torch.stack([(m[c][0] / self.count[key] / n[c]) if c in m else zero for c in cls], 1)
        return (w / w.sum(1, keepdim=True)).float().to(device)

    def table_values(self, torch, cls: list[str], ids: list[int], like: dict) -> dict:
        """layer -> [value heads, tokens, head dim] from the tables alone: a record-line token's vector by its
        identity (its class's mean where the token was never seen), any other token's by its class."""
        dev = like[self.layers[0]].device
        ci = torch.tensor([self.cslot.get(c, 255) for c in cls], device=dev)
        known = [(i, self.slot[ids[i]]) for i, c in enumerate(cls) if self.in_line(c) and ids[i] in self.slot]
        out = {}
        for l in self.layers:
            v = self.cls_sum[l][ci] / self.cls_n[ci].clamp_min(1)[:, None, None]
            if known:
                li, ti = (torch.tensor(x, device=dev) for x in zip(*known))
                v[li] = self.tok_sum[l][ti] / self.tok_n[ti].clamp_min(1)[:, None, None]
            out[l] = v.transpose(0, 1).contiguous()
        return out

    def outputs(self, torch, engine, att, V: dict):
        """The heads' outputs as a patch value [layers, 1, heads x head_dim] (other heads' columns are zero)."""
        d = engine.head_dim
        Z = torch.zeros((engine.n_layers, 1, engine.n_heads * d), device=att.device)
        for k, (l, h) in enumerate(self.heads):
            Z[l, 0, h * d:(h + 1) * d] = att[k].to(V[l].dtype) @ V[l][h // self.n_rep]
        return Z


FORMULAS = {     # name -> (finer classes, weights by place and field, log scale)
    "formula": (False, False, False),
    "formula, finer classes": (True, False, False),
    "formula, finer classes, by place and field": (True, True, False),
    "formula, finer classes, by place and field, log scale": (True, True, True),
}


def prep(engine, pair: dict, query: str, window=None, ask: str | None = None) -> dict | None:
    """A lookup up to its answer token: ids, layout, pointer tokens, the state before the answer token (with the
    question's tokens barred from the records in the blocks of ``window``, if given), classes of the other tokens."""
    one = pair["queries"][ask or query]
    ids, lay = one["ids"], one["lay"]
    ptr = pointer_tokens(lay, pair["code"])
    if ptr is None:
        return None
    _, s1, _ = engine.run([ids[:pair["n_ctx"]]])
    spec = {layer: (list(range(engine.n_heads)), [t for b in lay.blocks for t in b.header + b.line_tokens_all() + b.extra])
            for layer in range(int(window[0]) - 1, int(window[1]))} if window else None
    _, s2, _ = engine.run([ids[pair["n_ctx"]:-1]], state=s1, knock=[spec])
    return dict(ids=ids, lay=lay, ptr=ptr, s1=s1, s2=s2, spec=spec, n=len(ids) - 1, fine=fine_classes(pair, ask or query))


def fit_readers(engine, cfg: dict, cases: pd.Series, readers, patients: int, split: str = "fit", names=None) -> dict:
    """The reader formulas of ``FORMULAS`` fitted on CKD lookups; the first one also holds the value tables."""
    import torch
    cc = cfg["circuit"]
    names = names or list(FORMULAS)
    n_rep = engine.n_heads // engine.lm.config.num_key_value_heads
    Fs = {f: Formula(readers, n_rep, by=FORMULAS[f][1], log=FORMULAS[f][2]) for f in names}
    F0 = Fs[names[0]]
    for case in sorted(cases.index[cases == split])[:patients]:
        for arm, order, pair in circuit.pairs_of(engine, circuit.case_cells(case, cases, cfg), int(cc["fields"])):
            for query in prompts.QUERIES:
                pr = prep(engine, pair, query)
                if pr is None:
                    continue
                lg, _, _ = engine.run([[pr["ids"][-1]]], state=pr["s2"], keep=False, attn_heads=readers)
                margin = circuit.sign(query) * float(lg[0, pair["tp"]] - lg[0, pair["to"]])
                if cc["min_gap"] is not None and margin < float(cc["min_gap"]):
                    continue
                att = engine.attention_maps[0][:, 0, :pr["n"]]
                V = cached_values(engine, pr["s2"], F0.layers)
                for f, F in Fs.items():
                    cls = classes(pr["lay"], pr["n"], query, pair["code"], pr["ptr"], pr["fine"] if FORMULAS[f][0] else None)
                    F.add(torch, att, cls, pr["ids"][:pr["n"]], V if F is F0 else None, (pr["lay"].block(query).slot, pair["code"]))
    if not F0.count:
        raise ValueError("No fit lookups met the reader margin threshold")
    return Fs


def stage_reader(engine, d: Path, cfg: dict, cases: pd.Series) -> None:
    import torch
    rc, cc = cfg["circuit_reader"], cfg["circuit"]
    sets = program.named_sets(d, engine, cfg)
    readers = sets[rc.get("set", "readers")]
    names = [f for f in rc.get("formulas", list(FORMULAS)) if f in FORMULAS]
    best = rc.get("program_formula", names[-1])
    dims = engine.head_dims(readers)
    out = d / "circuit_reader"
    out.mkdir(exist_ok=True)
    held = [c for c in held_out_patients(cases, cfg, rc) if not (out / "rows" / f"{c}.parquet").exists()]
    if not held:
        return
    t0 = time.time()
    Fs = fit_readers(engine, cfg, cases, readers, int(rc["fit_patients"]), rc.get("fit_split", "fit"), names)
    F0 = Fs[names[0]]
    window = rc["convert_window"]

    def cls_of(pr, f, to, code):
        return classes(pr["lay"], pr["n"], to, code, pr["ptr"], pr["fine"] if FORMULAS[f][0] else None)

    def cond_of(pr, to, code):
        return pr["lay"].block(to).slot, code

    m0 = F0.mass[()]
    weights = pd.DataFrame({c: (v[0] / F0.count[()]).numpy() for c, v in m0.items()}, index=[f"{l}.{h}" for l, h in F0.heads]).T
    weights.to_csv(out / "class_weights.csv")
    (out / "fit.json").write_text(json.dumps(dict(
        lookups=F0.count[()], heads=F0.heads, token_vectors=len(F0.slot),
        numbers_per_head={f: sum(len(m) for k, m in F.mass.items() if F.by == (k != ()) or not F.by) for f, F in Fs.items()})))
    print(f"[circuit reader] fitted on {F0.count[()]} lookups: {len(m0)} classes, {len(F0.slot)} token vectors, "
          f"{time.time() - t0:.1f}s", flush=True)

    for n, case in enumerate(held):
        t0, rows, fid = time.time(), [], []
        for arm, order, pair in circuit.pairs_of(engine, circuit.case_cells(case, cases, cfg), int(cc["fields"])):
            code = pair["code"]
            for query in prompts.QUERIES:
                other = "own" if query == "person" else "person"
                s = circuit.sign(query)
                meta = dict(case_id=case, arm=arm, block_order=order, field=code, query=query)
                for context, knock, ask in (("owner asked", False, None), ("conversion blocks cannot see the records", True, None),
                                            ("the other owner asked", False, other)):
                    pr = prep(engine, pair, query, window if knock else None, ask)
                    if pr is None:
                        continue
                    V = cached_values(engine, pr["s2"], F0.layers)
                    ids_ = pr["ids"][:pr["n"]]
                    items = [dict(variant="none", to=query)]
                    for to in (query, other):
                        one = torch.zeros((len(F0.heads), pr["n"]), device=engine.device)
                        one[:, pr["ptr"][to]] = 1.0
                        table = F0.table_values(torch, cls_of(pr, names[0], to, code), ids_, V)
                        items.append(dict(variant="pointer", to=to, zpatch=[([pr["n"]], F0.outputs(torch, engine, one, V), dims)]))
                        items.append(dict(variant="pointer, table values", to=to, zpatch=[([pr["n"]], F0.outputs(torch, engine, one, table), dims)]))
                        for f, F in Fs.items():
                            att = F.attention(torch, cls_of(pr, f, to, code), engine.device, cond_of(pr, to, code))
                            items.append(dict(variant=f, to=to, zpatch=[([pr["n"]], F0.outputs(torch, engine, att, V), dims)]))
                            if f == best:
                                items.append(dict(variant="program (" + f + ", table values)", to=to,
                                                  zpatch=[([pr["n"]], F0.outputs(torch, engine, att, table), dims)]))
                    lg, _, _ = engine.run([[pr["ids"][-1]]] * len(items), state=pr["s2"].select([0] * len(items)), keep=False,
                                     knock=[pr["spec"]] * len(items) if pr["spec"] else None, zpatch=[it.get("zpatch") for it in items],
                                     zcapture=[[pr["n"]]] + [None] * (len(items) - 1), attn_heads=readers if context == "owner asked" else None)
                    clean = float(lg[0, pair["tp"]] - lg[0, pair["to"]])
                    for i, it in enumerate(items):
                        raw = float(lg[i, pair["tp"]] - lg[i, pair["to"]])
                        tok = pair["tp"] if it["to"] == "person" else pair["to"]
                        rows.append(dict(meta, context=context, variant=it["variant"], aimed="the asked record" if it["to"] == query
                                         else "the other record", margin=raw * (1 if it["to"] == "person" else -1),
                                         top=int(lg[i].argmax()) == tok, same_answer_as_model=(raw > 0) == (clean > 0),
                                         margin_change=abs(raw - clean)))
                    if context == "owner asked" and s * clean > 0:
                        # each formula against the heads on the unedited lookup
                        real = engine.attention_maps[0][:, 0, :pr["n"]]
                        real = real / real.sum(1, keepdim=True)
                        z = engine.zcaptured[0][1][:, 0].float()
                        dd = engine.head_dim
                        for f, F in Fs.items():
                            cls = cls_of(pr, f, query, code)
                            att = F.attention(torch, cls, engine.device, cond_of(pr, query, code))
                            Zf = F0.outputs(torch, engine, att, V)[:, 0]
                            Zp = F0.outputs(torch, engine, att, F0.table_values(torch, cls_of(pr, names[0], query, code), ids_, V))[:, 0]
                            for k, (l, h) in enumerate(F0.heads):
                                a, b_, c = (x[l, h * dd:(h + 1) * dd] for x in (z, Zf, Zp))
                                fid.append(dict(meta, formula=f, layer=l, head=h, shared_attention=float(torch.minimum(real[k], att[k]).sum()),
                                                cos_formula=float(torch.cosine_similarity(a, b_, 0)),
                                                cos_program=float(torch.cosine_similarity(a, c, 0)),
                                                on_value_token=float(real[k, pr["ptr"][query]]),
                                                formula_on_value_token=float(att[k, pr["ptr"][query]])))
        write_rows(out / "fidelity" / f"{case}.parquet", fid)
        write_rows(out / "rows" / f"{case}.parquet", rows)
        print(f"[circuit reader] {n + 1}/{len(held)} patients, {len(rows)} runs, {time.time() - t0:.1f}s", flush=True)


def stage_chain(engine, d: Path, cfg: dict, cases: pd.Series) -> None:
    """Every replacement at once, added one at a time. The program reads the prompt's text and supplies: place, owner
    and field as table vectors in every upstream head (and upstream MLP); the readers as code (class-weight attention
    over the cached tokens, value vectors of the model or of the token table); the late MLPs (and the remaining late
    heads) as tables of the value the program read at the pointed token. Each rung is also run with the program
    stating the other record (place negated, readers aimed at it, its value): the answer should follow."""
    import torch
    kc, tc = cfg["circuit_chain"], cfg["circuit_tables"]
    out = d / "circuit_chain"
    held = [c for c in held_out_patients(cases, cfg, kc) if not (out / "rows" / f"{c}.parquet").exists()]
    if not held:
        return
    sets = program.named_sets(d, engine, cfg)
    readers = sets["readers"]
    rdims = engine.head_dims(readers)
    every = [(l, h) for l in range(engine.n_layers) for h in range(engine.n_heads)]
    b = int(kc["boundary"])
    other_heads = set(every) - set(readers)
    up = engine.head_dims(sorted(x for x in other_heads if x[0] < b))
    late_other = engine.head_dims(sorted(x for x in other_heads if x[0] >= b))
    up_layers, late_layers = list(range(b)), list(range(b, engine.n_layers))
    t0 = time.time()
    TZ, TM = head_tables.fit_both(engine, cfg, cases, int(kc["fit_patients"]), kc.get("fit_split", "fit"))
    best = kc.get("formula", list(FORMULAS)[-1])
    Fs = fit_readers(engine, cfg, cases, readers, int(kc["reader_fit_patients"]), kc.get("fit_split", "fit"), [list(FORMULAS)[0], best])
    F0, F = Fs[list(FORMULAS)[0]], Fs[best]
    out.mkdir(exist_ok=True)
    print(f"[chain] fitted, {time.time() - t0:.1f}s", flush=True)
    for n, case in enumerate(held):
        rows = []
        for lk in head_tables.lookups(engine, case, cases, cfg, int(tc["fields"])):
            margin, logits, s1 = head_tables.native_lookup(engine, lk)
            if not TZ.usable(lk) or margin < float(tc["min_margin"]):
                continue
            pair, ids, query = lk["pair"], lk["ids"], lk["query"]
            other = "own" if query == "person" else "person"
            lay = pair["queries"][query]["lay"]
            ptr = pointer_tokens(lay, pair["code"])
            if ptr is None:
                continue
            n_ctx, last = pair["n_ctx"], len(ids) - 1
            pos = list(range(lk["cut"], len(ids)))
            fine = fine_classes(pair, query)
            meta = dict(case_id=case, arm=lk["arm"], block_order=lk["block_order"], field=lk["field"], query=query)
            native_top = int(logits.argmax())
            rows.append(dict(meta, rung="the model", states="", margin=margin,
                             top_right=native_top == lk["value"], top_other=native_top == lk["other_value"]))
            for states, pl, to, val in (("the prompt's record", lk["place"], query, lk["value"]),
                                        ("the other record", -lk["place"], other, lk["other_value"])):
                ZU, MU = TZ.predict(torch, lk, pl, lk["owner"], None), TM.predict(torch, lk, pl, lk["owner"], None)
                ZF, MF = TZ.predict(torch, lk, pl, lk["owner"], val), TM.predict(torch, lk, pl, lk["owner"], val)
                cls = classes(lay, last, to, pair["code"], ptr, fine)
                cls0 = classes(lay, last, to, pair["code"], ptr, None)
                rungs = [   # name, head patches, MLP patches, readers: None | "model values" | "table values"
                    ("1 upstream heads from tables", [(pos, ZU, up)], None, None),
                    ("2 + upstream MLPs from tables", [(pos, ZU, up)], [(pos, MU, up_layers)], None),
                    ("3 + readers as code, the model's value vectors", [(pos, ZU, up)], [(pos, MU, up_layers)], "model"),
                    ("4 + readers' value vectors from the token table", [(pos, ZU, up)], [(pos, MU, up_layers)], "table"),
                    ("5 + late MLPs from tables of the value read", [(pos, ZU, up)], [(pos, MU, up_layers), (pos, MF, late_layers)], "table"),
                    ("6 + the other late heads from tables of the value read", [(pos, ZU, up), (pos, ZF, late_other)],
                     [(pos, MU, up_layers), (pos, MF, late_layers)], "table")]
                for name, zp, mp, rd in rungs:
                    _, s2, _ = engine.run([ids[n_ctx:last]], state=s1, zpatch=[zp], mpatch=[mp])
                    zp3 = list(zp)
                    if rd:
                        V = cached_values(engine, s2, F0.layers)
                        att = F.attention(torch, cls, engine.device, (lay.block(to).slot, pair["code"]))
                        if rd == "table":
                            V = F0.table_values(torch, cls0, ids[:last], V)
                        zp3.append(([last], F0.outputs(torch, engine, att, V), rdims))
                    lg, _, _ = engine.run([[ids[last]]], state=s2, keep=False, zpatch=[zp3], mpatch=[mp])
                    m = float(lg[0, lk["value"]] - lg[0, lk["other_value"]])
                    top = int(lg[0].argmax())
                    rows.append(dict(meta, rung=name, states=states, margin=m, top_right=top == lk["value"], top_other=top == lk["other_value"]))
        write_rows(out / "rows" / f"{case}.parquet", rows)
        print(f"[chain] {n + 1}/{len(held)} patients, {len(rows)} runs", flush=True)


def reader_tables(d: Path, cfg: dict) -> dict:
    r = read_rows(d / "circuit_reader" / "rows")
    if r.empty:
        return {}
    r["won"] = r.margin > 0
    for c in ("same_answer_as_model", "margin_change"):        # (rows written before these were recorded)
        if c not in r:
            r[c] = np.nan
    f = read_rows(d / "circuit_reader" / "fidelity")
    if "formula" not in f.columns:
        return {"reader": r.groupby(["context", "variant", "aimed"]).agg(lookups=("won", "size"), to_target=("won", "mean"),
                                                                         top_is_target=("top", "mean"), margin=("margin", "mean")).reset_index()}
    out = {"reader": r.groupby(["context", "variant", "aimed"]).agg(
        lookups=("won", "size"), to_target=("won", "mean"), top_is_target=("top", "mean"), margin=("margin", "mean"),
        same_answer_as_model=("same_answer_as_model", "mean"), margin_change=("margin_change", "mean")).reset_index()}
    if not f.empty:
        out["reader_fidelity"] = f.groupby(["formula", "layer", "head"]).agg(
            lookups=("cos_formula", "size"), shared_attention=("shared_attention", "mean"), cos_formula=("cos_formula", "mean"),
            cos_program=("cos_program", "mean"), on_value_token=("on_value_token", "mean"),
            formula_on_value_token=("formula_on_value_token", "mean")).reset_index()
        out["reader_fidelity_formulas"] = f.groupby("formula").agg(
            shared_attention=("shared_attention", "mean"), cos_formula=("cos_formula", "mean"), cos_program=("cos_program", "mean"),
            cos_formula_worst_head=("cos_formula", lambda v: v.groupby([f.loc[v.index, "layer"], f.loc[v.index, "head"]]).mean().min())).reset_index()
    return out


def chain_tables(d: Path) -> dict:
    r = read_rows(d / "circuit_chain" / "rows")
    if r.empty:
        return {}
    r["right"], r["other"] = r.margin > 0, r.margin < 0
    t = r.groupby(["rung", "states"]).agg(lookups=("right", "size"), right_value=("right", "mean"), other_value=("other", "mean"),
                                           right_is_top=("top_right", "mean"), other_is_top=("top_other", "mean"), margin=("margin", "mean")).reset_index()
    return {"chain": t, "chain_fields": r[r.states == "the prompt's record"].pivot_table(index="rung", columns="field", values="right").reset_index()}
