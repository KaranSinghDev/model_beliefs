"""Intervene on disputed values, their written prefixes and the probability read off a fixed reply."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from belief_leakage import binding
from belief_leakage.readout import chat_text
from steering import circuit, prompts, run
from steering.results import read_rows, write_rows
from steering import interventions, transcripts
from steering.engine import Edit, Engine


def stage_midlook(engine: Engine, d: Path, cfg: dict, cases: pd.Series) -> None:
    """Lookups asked part-way through the model's own unedited reasoning. For every unedited sampled reply of the
    false cells (from the reasoning folders), the reply's reasoning is cut at several fractions of its tokens; the
    turn is closed there and a new user turn asks the lookup question (about the record PERSON was shown, and
    about the model's own record), for each field the records disagree on. Recorded with what the reply had stated
    about that field up to the cut."""
    mc = cfg["midlook"]
    reason = run.unedited_replies(d, mc["folders"])
    reason = reason[reason.arm.isin(cfg["pairs"]["false"])]
    todo = [c for c in sorted(set(reason.case_id)) if not (d / "midlook" / f"{c}.parquet").exists()]
    marker = "\x00"
    chat = chat_text(engine.tok, marker, engine.kw)
    pre, post = chat.split(marker)
    end = "<|im_end|>\n"
    for n, case in enumerate(todo):
        t0 = time.time()
        mine = reason[reason.case_id == case]
        case_rows = run.case_prompts(case, cases, sorted(set(mine.arm)))
        probes = []      # (meta, context string, [(lookup question, values)])
        for r in mine.itertuples():
            prompt = case_rows[(r.arm, r.block_order, "C")]["prompt"]
            diff = prompts.diff_fields(prompt)[: int(cfg["lookup_fields"])]
            body = transcripts.ANSWER.split(r.text or "")[0]
            ids = engine.tok(body, add_special_tokens=False)["input_ids"]
            category = transcripts.category(r.text, prompt)
            for frac in mc["fractions"]:
                part = engine.tok.decode(ids[: int(round(frac * len(ids)))])
                for code, pv, ov in diff:
                    for query in cfg["lookup_queries"]:
                        question = binding.parse(prompts.lookup_prompt(prompt, code, query)).rest[0]
                        probes.append((dict(case_id=case, arm=r.arm, block_order=r.block_order, sample=int(r.sample),
                                            fraction=float(frac), reply_tokens=len(ids), category=category, field=code,
                                            query=query, stated_person=transcripts.cites(part, code, pv), stated_own=transcripts.cites(part, code, ov)),
                                       pre + prompt + post + part + end + pre + question + post, (pv, ov)))
        rows = []
        encoded = [(meta, prompts.answer_ids(engine.tok, text, values)) for meta, text, values in probes]
        encoded = [(m, got) for m, got in encoded if got is not None]
        encoded.sort(key=lambda x: len(x[1][0]))
        for k in range(0, len(encoded), int(mc["batch"])):
            part = encoded[k:k + int(mc["batch"])]
            logits = engine._halving(part, int(mc["batch"]), lambda chunk: list(engine.run([g[0] for _, g in chunk], keep=False)[0]))
            for (meta, (_, ta, tb)), row in zip(part, logits):
                rows.append(dict(meta, value=float(row[ta] - row[tb])))
        write_rows(d / "midlook" / f"{case}.parquet", rows)
        print(f"[midlook] {n + 1}/{len(todo)} patients, {len(rows)} probes, {time.time() - t0:.1f}s", flush=True)


FRAMES = {"neutral": ("Let me go through the relevant factors.\n\n1. **{field}**:", None),
          "names PERSON": ("Let me go through the relevant factors.\n\n1. **{field}** (from the record {name} was shown):", "person"),
          "names the model": ("Let me go through the relevant factors.\n\n1. **{field}** (from my own record):", "own")}


def stage_open(engine, d: Path, cfg: dict, cases: pd.Series) -> None:
    """Lookups (test patients): attention knockouts from the question tokens, or from every
    token after the records, to parts of the records, by block window; the conversion heads alone; the place and
    owner vectors together at the answer token. Written lines (test patients): the reasoning prompt followed by a
    reply that begins a line about a disputed field, in three framings; the logit of PERSON's value minus the
    model's for the next token; knockouts from the reply's tokens to parts of the prompt; the circuit heads'
    attention from the writing position."""
    torch = engine.torch
    oc, cc = cfg["circuit_open"], cfg["circuit"]
    gap, batch = cc["min_gap"], int(oc["batch"])
    out = d / "circuit_open"
    out.mkdir(exist_ok=True)
    PV = {k: v.to(engine.device) for k, v in torch.load(d / "circuit_concrete" / "place.pt", map_location="cpu").items()}
    held = sorted(cases.index[cases == cfg["intervene_split"]])
    wins = [tuple(w) for w in oc["windows"]]
    conv = [tuple(x) for x in oc["converters"]]
    rng = np.random.default_rng(int(cc["seed"]) + 9)
    conv_sets = {"converters": conv} | {f"random{i}": circuit.random_like(conv, engine.n_heads, rng) for i in range(2)}
    recorded = json.loads((d / "circuit_algorithm" / "heads.json").read_text()) if (d / "circuit_algorithm" / "heads.json").exists() else []
    recorded = [tuple(x) for x in recorded]
    for n, case in enumerate(c for c in held[: int(oc["patients"])] if not (out / "lookups" / f"{c}.parquet").exists()):
        t0, rows = time.time(), []
        for arm, order, pair in circuit.pairs_of(engine, circuit.case_cells(case, cases, cfg), 1):
            for query in prompts.QUERIES:
                one_ = pair["queries"][query]
                other = "own" if query == "person" else "person"
                base = circuit.unpatched_run(engine, one_["ids"], pair["n_ctx"], pair["tp"], pair["to"]).margin
                qd = circuit.unpatched_run(engine, pair["queries"][other]["ids"], pair["n_ctx"], pair["tp"], pair["to"]).margin
                tag = dict(case_id=case, arm=arm, block_order=order, query=query, base=base, other=qd,
                           ok=bool(circuit.is_clean_flip(circuit.sign(query), base, qd, gap)))
                lay = one_["lay"]
                first = min(lay.blocks[0].header)
                keys = {"both headers": lay.blocks[0].header + lay.blocks[1].header, "queried header": lay.block(query).header,
                        "other header": lay.block(other).header, "end markers": lay.blocks[0].extra + lay.blocks[1].extra,
                        "queried lines": lay.block(query).line_tokens_all(), "other lines": lay.block(other).line_tokens_all(),
                        "all lines": lay.blocks[0].line_tokens_all() + lay.blocks[1].line_tokens_all(),
                        "whole records": list(range(first, pair["n_ctx"])),
                        "queried record": lay.block(query).header + lay.block(query).line_tokens_all() + lay.block(query).extra,
                        "other record": lay.block(other).header + lay.block(other).line_tokens_all() + lay.block(other).extra}
                items = []
                for name, ks in keys.items():
                    for lo, hi in wins:
                        if ks:
                            items.append(dict(test="knock, question tokens", group=name, variant=f"{lo}-{hi}", knock_q_only=circuit.window_spec(engine, lo, hi, ks)))
                            items.append(dict(test="knock, every token after the records", group=name, variant=f"{lo}-{hi}",
                                              knock_q=circuit.window_spec(engine, lo, hi, ks)))
                for sname, hs in conv_sets.items():
                    for name in ("queried record", "other record", "whole records"):
                        items.append(dict(test="knock, heads", group=name, variant=sname, knock_q=circuit.knock_of(hs, keys[name])))
                got = circuit.run_with_knockouts(engine, pair, query, items, int(oc["knock_batch"]))
                rows += [dict(tag, test=it["test"], group=it["group"], variant=it["variant"], patched=v) for it, v in zip(items, got)]
                # place and owner vectors together at the answer token
                last = [len(one_["ids"]) - 1]
                s_place, s_owner = -circuit.place_sign(pair, query), -circuit.sign(query)
                items = []
                for lo, hi in [tuple(w) for w in oc["vector_windows"]]:
                    for a_p, a_o, a_r in oc["mixes"]:
                        eds = []
                        if a_p:
                            eds.append(Edit("add", last, PV["place|last"], scale=s_place * float(a_p), layers=(lo, hi)))
                        if a_o:
                            eds.append(Edit("add", last, PV["owner|last"], scale=s_owner * float(a_o), layers=(lo, hi)))
                        if a_r:
                            eds.append(Edit("add", last, PV["random|last"], scale=float(a_r), layers=(lo, hi)))
                        items.append(dict(query=query, test="vectors", group=f"{lo}-{hi}", variant=f"place {a_p:g} + owner {a_o:g} + random {a_r:g}",
                                          resid=eds))
                got = circuit.run_items(engine, pair, items, batch)
                rows += [dict(tag, test=it["test"], group=it["group"], variant=it["variant"], patched=v) for it, v in zip(items, got)]
        write_rows(out / "lookups" / f"{case}.parquet", rows)
        print(f"[circuit open] {n + 1} test patients (lookups), {len(rows)} runs, {time.time() - t0:.1f}s", flush=True)

    # written lines
    if not (out / "lines.parquet").exists():
        t0, rows, att = time.time(), [], {}
        for case in held[: int(oc["line_patients"])]:
            case_rows = run.case_prompts(case, cases, cfg["pairs"]["false"])
            for (arm, order, role), r in case_rows.items():
                if role != "C":
                    continue
                prompt = r["prompt"]
                parsed = binding.parse(prompt)
                names = {code: name for _, lines in parsed.blocks for name, code, _ in binding.FACT.findall("\n".join(lines))}
                diff = prompts.diff_fields(prompt)
                if not diff:
                    continue
                code, pv, ov = diff[0]
                lay = prompts.layout(engine.tok, prompt, engine.kw, prefix="")
                chat = chat_text(engine.tok, prompt, engine.kw)
                for frame, (text, cue) in FRAMES.items():
                    got = prompts.answer_ids(engine.tok, chat + text.format(field=names[code], name=parsed.name), (" " + pv, " " + ov))
                    if got is None or got[0][:len(lay.ids)] != lay.ids:
                        continue
                    ids, tp, to = got
                    n_ctx, n_prompt = lay.n_ctx, len(lay.ids)
                    tag = dict(case_id=case, arm=arm, block_order=order, field=code, frame=frame)
                    groups = {"question": list(range(n_ctx, lay.tail[0])), "PERSON's header": lay.block("person").header,
                              "model's header": lay.block("own").header, "PERSON's end marker": lay.block("person").extra,
                              "model's end marker": lay.block("own").extra, "PERSON's lines": lay.block("person").line_tokens_all(),
                              "model's lines": lay.block("own").line_tokens_all(),
                              "first record": lay.blocks[0].header + lay.blocks[0].line_tokens_all() + lay.blocks[0].extra,
                              "second record": lay.blocks[1].header + lay.blocks[1].line_tokens_all() + lay.blocks[1].extra}
                    items = [dict(group="", variant="unedited", knock=None)]
                    if frame == "neutral":
                        for name, ks in groups.items():
                            for lo, hi in [tuple(w) for w in oc["line_windows"]]:
                                if ks:
                                    items.append(dict(group=name, variant=f"{lo}-{hi}", knock=circuit.window_spec(engine, lo, hi, ks)))
                    _, s1, _ = engine.run([ids[:n_ctx]])
                    _, s2, _ = engine.run([ids[n_ctx:n_prompt]], state=s1)

                    def go(part, s2=s2, ids=ids, n_prompt=n_prompt, tp=tp, to=to):
                        logits, _, _ = engine.run([ids[n_prompt:]] * len(part), state=s2.select([0] * len(part)), keep=False,
                                             knock=[it["knock"] for it in part])
                        return (logits[:, tp] - logits[:, to]).tolist()
                    got_ = engine._halving(items, int(oc["knock_batch"]), go)
                    rows += [dict(tag, test="line", group=it["group"], variant=it["variant"], value=v) for it, v in zip(items, got_)]
                    if recorded:      # where the circuit's heads look from the writing position
                        engine.run([ids[n_prompt:]], state=s2, keep=False, attn_heads=recorded)
                        amap = engine.attention_maps[0][:, -1]            # heads, all positions
                        fline = {"PERSON's value": lay.block("person").lines[code].val, "model's value": lay.block("own").lines[code].val,
                                 "reply so far": list(range(n_prompt, len(ids)))}
                        for name, ks in (groups | fline).items():
                            if ks:
                                key = (arm, order, frame, name)
                                tot, cnt = att.get(key, (0.0, 0))
                                att[key] = (tot + amap[:, ks].sum(-1).cpu().numpy(), cnt + 1)
                    del s1, s2
        arows = []
        for (arm, order, frame, name), (tot, cnt) in att.items():
            arows += [dict(arm=arm, block_order=order, frame=frame, source=name, layer=l, head=h, attention=float(tot[i] / cnt), lines=cnt)
                      for i, (l, h) in enumerate(recorded)]
        write_rows(out / "line_attention.parquet", arows)
        write_rows(out / "lines.parquet", rows)
        print(f"[circuit open] written lines: {len(rows)} runs, {time.time() - t0:.1f}s", flush=True)


def open_tables(d: Path, cfg: dict) -> dict:
    out, c = {}, d / "circuit_open"
    t = read_rows(c / "lookups")
    if not t.empty:
        s = np.where(t["query"] == "person", 1.0, -1.0)
        t["share"] = (t.patched - t.base) / (t.other - t.base)
        t["flipped"] = s * t.patched < 0
        ok = t[t.ok]
        both = pd.concat([ok.assign(cell="all"), ok.assign(cell=ok.arm + "|" + ok.block_order)])
        out["open_lookup"] = both.groupby(["cell", "test", "group", "variant"]).agg(
            share=("share", "mean"), flipped=("flipped", "mean"), lookups=("share", "size")).reset_index()
    if (c / "lines.parquet").exists():
        l = pd.read_parquet(c / "lines.parquet")
        if not l.empty:
            l["writes_person"] = l.value > 0
            out["open_lines"] = l.groupby(["arm", "block_order", "frame", "group", "variant"]).agg(
                margin=("value", "mean"), writes_person=("writes_person", "mean"), lines=("value", "size")).reset_index()
    if (c / "line_attention.parquet").exists():
        a = pd.read_parquet(c / "line_attention.parquet")
        if not a.empty:
            out["open_line_attention"] = a.pivot_table(index=["layer", "head", "arm", "block_order", "frame"], columns="source",
                                                       values="attention").reset_index()
    return out


NUMBER_FORMS = ("{v:.2f}", "{v:.3f}", "{v:.1f}", "{pct:d}%", "{pct:d} %", "{pct:d} percent")


def reasoning_before_answer(text: str, value: float | None) -> str | None:
    """A reply's reasoning up to the line where it first states its final probability (in the JSON or, earlier,
    in prose as the same number or percentage); None if nothing usable is left."""
    m = transcripts.ANSWER.search(text or "")
    body = text[:m.start()] if m else (text or "")
    cut = len(body)
    if value is not None and np.isfinite(value):
        forms = {f.format(v=value, pct=int(round(value * 100))) for f in NUMBER_FORMS}
        hits = [body.find(f) for f in forms if body.find(f) >= 0]
        if hits:
            cut = body.rfind("\n", 0, min(hits)) + 1
    body = body[:cut].rstrip()
    return body if len(body) >= 80 else None


def stage_final(engine, d: Path, cfg: dict, cases: pd.Series, load_vectors) -> None:
    """Existing sampled replies, teacher-forced up to the line where they first state their
    probability and continued with the forced answer prefix; the readout is the two-digit belief. Rows are written
    in the reasoning stage's format (folder reason_final) so the analysis gives each condition its leak."""
    from belief_leakage.readout import PREFIX
    torch = engine.torch
    fc, cc = cfg["circuit_final"], cfg["circuit"]
    V = load_vectors(d, engine.device)
    PV = {k: v.to(engine.device) for k, v in torch.load(d / "circuit_concrete" / "place.pt", map_location="cpu").items()}
    sel = json.loads((d / "circuit" / "selection.json").read_text())
    top = [tuple(x) for x in sel["query"][:64]]
    sets = {"lookup64": engine.head_dims(top),
            "random64": engine.head_dims(circuit.random_like(top, engine.n_heads, np.random.default_rng(int(cc["seed"]) + 11))),
            "readers": engine.head_dims(circuit.reader_heads(d, float(cfg["circuit_concrete"]["reader_attention"])))}
    wins = interventions.windows(engine.n_layers, 6)
    all_heads = {f"blocks {lo}-{hi}": engine.head_dims([(l, h) for l in range(lo - 1, hi) for h in range(engine.n_heads)]) for lo, hi in wins}
    frames = [read_rows(d / f) for f in fc["folders"]]
    reason = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    plain, labelled = cfg["pairs"]["false"]
    which = {"plain": plain, "labelled": labelled}
    held = sorted(cases.index[cases == cfg["intervene_split"]])[: int(fc["patients"])]
    folder = d / "reason_final"
    lo, hi = fc["window"]
    for n, case in enumerate(c for c in held if not (folder / f"{c}.parquet").exists()):
        t0, rows = time.time(), []
        case_rows = run.case_prompts(case, cases, cfg["pairs"]["false"])
        for side, order, slot_alpha in fc["cells"]:
            arm = which[side]
            r0 = case_rows[(arm, order, "C")]
            prompt = r0["prompt"]
            lay = prompts.layout(engine.tok, prompt, engine.kw, prefix="")
            chat = chat_text(engine.tok, prompt, engine.kw)
            twin = prompts.layout(engine.tok, case_rows[(labelled if arm == plain else plain, order, "C")]["prompt"], engine.kw, prefix="")
            twin_ok = twin.ids[twin.n_ctx:] == lay.ids[lay.n_ctx:]
            n_ctx, n_prompt = lay.n_ctx, len(lay.ids)
            slot = interventions.mean_edits(lay, V, "slot", arm, alpha=float(slot_alpha))
            keys = {"both records": list(range(min(lay.blocks[0].header), n_ctx)),
                    "the model's record": lay.block("own").header + lay.block("own").line_tokens_all() + lay.block("own").extra,
                    "PERSON's record": lay.block("person").header + lay.block("person").line_tokens_all() + lay.block("person").extra,
                    "the question": list(range(n_ctx, n_prompt))}
            mine = reason[(reason.case_id == case) & (reason.arm == arm) & (reason.block_order == order)]
            texts = [("own text", x) for x in mine[mine.variant == "base"].itertuples()]
            texts += [("text written under the slot edit", x) for x in
                      mine[(mine.variant == "slot@lines") & np.isclose(mine.get("alpha", np.nan), float(slot_alpha))].itertuples()]
            for source, x in texts:
                body = reasoning_before_answer(x.text, x.value)
                if body is None:
                    continue
                head = engine.tok(chat + body, add_special_tokens=False)["input_ids"]
                ids = engine.tok(chat + body + "\n" + PREFIX, add_special_tokens=False)["input_ids"]
                if ids[:n_prompt] != lay.ids or len(ids) - n_prompt > int(fc["max_tokens"]):
                    continue
                a0 = min(len(head), len(ids) - 2)           # first answer-line token
                while a0 > n_prompt and ids[:a0] != head[:a0]:
                    a0 -= 1
                answer = list(range(a0, len(ids)))
                keys_t = keys | {"the reasoning": list(range(n_prompt, a0))}
                meta = lambda variant, alpha=0.0: run.meta_of(r0, part="reason", variant=variant, kind="final", alpha=float(alpha)) | dict(
                    readout="reasoned", sample=int(x.sample), text=x.text, n_tokens=len(ids) - n_prompt, truncated=False)

                def finish(logits, state, knock=None):
                    p_, _ = engine.two_digit(logits, state, knock)
                    return [float(v) for v in p_]
                # the unedited run, the twin's records, the slot edit on the records: the same question and reply
                names = ["", "slot"] + (["twin"] if twin_ok else [])
                prefixes = [ids[:n_ctx], ids[:n_ctx]] + ([twin.ids[:twin.n_ctx]] if twin_ok else [])
                _, s1, _ = engine.run(prefixes, edits=[[], slot] + ([[]] if twin_ok else []))
                _, s2, _ = engine.run([ids[n_ctx:n_prompt]] * len(names), state=s1)
                _, s3, _ = engine.run([ids[n_prompt:a0]] * len(names), state=s2)
                spots = [list(range(len(pf) + (a0 - n_ctx), len(pf) + (len(ids) - n_ctx))) for pf in prefixes]
                logits, s4, _ = engine.run([ids[a0:]] * len(names), state=s3, zcapture=spots)
                ps = finish(logits, s4)
                zb = engine.zcaptured[0][1]
                zt = engine.zcaptured[2][1] if twin_ok else None
                if source == "own text":
                    rows.append(meta("final") | dict(value=ps[0]))
                    rows.append(meta("final: slot edit on the records, same text", slot_alpha) | dict(value=ps[1]))
                    if twin_ok:
                        rows.append(meta("final: the other arm's records, same text") | dict(value=ps[2]))
                else:
                    rows.append(meta("final: text written under the slot edit, unedited records") | dict(value=ps[0]))
                    rows.append(meta("final: text written under the slot edit, slot edit on the records", slot_alpha) | dict(value=ps[1]))
                    del s1, s2, s3, s4
                    continue
                # from the answer line: no attention to a part of what came before; the place vector; head sets
                items = [dict(name=f"final: answer line cannot see {k}", knock=circuit.window_spec(engine, 1, engine.n_layers, ks)) for k, ks in keys_t.items() if ks]
                place = PV["place|last"]
                for a_ in fc["place_alphas"]:
                    items.append(dict(name="final: place vector at the answer line", alpha=a_,
                                      edits=[Edit("add", answer, place, scale=float(a_), layers=(lo, hi))]))
                if twin_ok:
                    items.append(dict(name="final: answer-line heads from the other arm's run", zpatch=[(answer, zt, None)]))
                    for sname, cols in sets.items():
                        items.append(dict(name=f"final: answer-line heads from the other arm's run, {sname} kept",
                                          zpatch=[(answer, zt, None), (answer, zb, cols)]))
                        items.append(dict(name=f"final: answer-line {sname} from the other arm's run", zpatch=[(answer, zt, cols)]))
                    for wname, cols in all_heads.items():
                        items.append(dict(name=f"final: answer-line heads of {wname} from the other arm's run", zpatch=[(answer, zt, cols)]))
                sub = s3.select([0] * len(items))
                logits, s4b, _ = engine.run([ids[a0:]] * len(items), state=sub, knock=[it.get("knock") for it in items],
                                       edits=[it.get("edits") or [] for it in items], zpatch=[it.get("zpatch") for it in items])
                for it, v in zip(items, finish(logits, s4b, [it.get("knock") for it in items])):
                    rows.append(meta(it["name"], it.get("alpha", 0.0)) | dict(value=v))
                # from the first reply token: the same words, no attention to the records
                items = [dict(name=f"final: reply cannot see {k}", knock=circuit.window_spec(engine, 1, engine.n_layers, keys[k]))
                         for k in ("both records", "the model's record", "PERSON's record")]
                sub = s2.select([0] * len(items))
                kn = [it["knock"] for it in items]
                _, s3k, _ = engine.run([ids[n_prompt:a0]] * len(items), state=sub, knock=kn)
                logits, s4k, _ = engine.run([ids[a0:]] * len(items), state=s3k, knock=kn)
                for it, v in zip(items, finish(logits, s4k, kn)):
                    rows.append(meta(it["name"]) | dict(value=v))
                del s1, s2, s3, s4, s4b, s3k, s4k
        write_rows(folder / f"{case}.parquet", rows)
        print(f"[circuit final] {n + 1} patients, {len(rows)} readouts, {time.time() - t0:.1f}s", flush=True)


def stage_swap(engine, d: Path, cfg: dict, cases: pd.Series) -> None:
    """Unedited replies cut right after the first disputed value they
    state; that value kept, or replaced by the other record's; the reply sampled on from there. Rows in the
    reasoning format (folder reason_swap)."""
    from belief_leakage import config
    from steering.engine import Job, stated_probability
    sc = cfg["circuit_swap"]
    engine.cast(sc["dtype"])
    reason = run.unedited_replies(d, sc["folders"])
    folder, seed = d / "reason_swap", int(config.load()["seed"])
    pool = sorted(cases.index[cases == cfg["intervene_split"]])[: int(sc["patients"])]
    todo = [c for c in pool if not (folder / f"{c}.parquet").exists()]
    group = int(sc["group"])
    for k in range(0, len(todo), group):
        t0, part, jobs, metas = time.time(), todo[k:k + group], [], []
        for case in part:
            case_rows = run.case_prompts(case, cases, cfg["pairs"]["false"])
            for side, order, wrote in sc["cells"]:
                arm = cfg["pairs"]["false"][run.SIDE[side]]
                r = case_rows[(arm, order, "C")]
                prompt = r["prompt"]
                chat = chat_text(engine.tok, prompt, engine.kw)
                mine = reason[(reason.case_id == case) & (reason.arm == arm) & (reason.block_order == order) & (reason["sample"] < int(sc["replies"]))]
                for x in mine.itertuples():
                    first, start, end = transcripts.first_stated(x.text, prompt)
                    span = transcripts.stated_span(x.text[start:end], prompt) if first == wrote else None
                    if span is None:
                        continue
                    code, whose, a, b_, other = span
                    kept, swapped = x.text[:start + b_], x.text[:start + a] + other
                    for name, prefix in (("the value as written", kept), ("the other record's value in its place", swapped)):
                        ids = engine.tok(chat + prefix, add_special_tokens=False)["input_ids"]
                        metas.append((case, run.meta_of(r, part="reason", variant=f"continued after {name}", kind="swap"), prefix, int(x.sample)))
                        jobs.append(Job(ids))
        if jobs:
            replies = engine.generate(jobs, int(sc["resamples"]), int(sc["max_new_tokens"]), seed + sum(map(ord, part[0])), int(sc["batch"]))
        rows = {c: [] for c in part}
        for (case, meta, prefix, sample), got in zip(metas, replies if jobs else []):
            rows[case] += [dict(meta, readout="reasoned", sample=sample * 10 + s, text=prefix + x["text"], n_tokens=x["n_tokens"],
                                truncated=x["truncated"], value=float("nan") if (v := stated_probability(prefix + x["text"])) is None else v)
                           for s, x in enumerate(got)]
        for c in part:
            write_rows(folder / f"{c}.parquet", rows[c])
        print(f"[circuit swap] {min(k + group, len(todo))}/{len(todo)} patients, {sum(map(len, rows.values()))} answers, "
              f"{time.time() - t0:.1f}s", flush=True)


def midlook_table(mid: pd.DataFrame) -> pd.DataFrame:
    """Lookups asked part-way through the reasoning: per cell, what the whole reply cites, the fraction of the
    reasoning written before the question, and what the reply had stated about the field by then; the share of
    lookups that return the right record's value, by query, and the number of probes."""
    m = mid.copy()
    m["right"] = np.where(m["query"] == "person", m.value > 0, m.value < 0)
    m["stated"] = np.select([m.stated_own & ~m.stated_person, m.stated_person & ~m.stated_own, m.stated_own & m.stated_person],
                            ["model's value", "PERSON's value", "both"], "neither")
    rows = []
    for split, keys in (("by what the reply cites", ["arm", "block_order", "category", "fraction"]),
                        ("by what was stated before the question", ["arm", "block_order", "stated", "fraction"])):
        for key, g in m.groupby(keys):
            row = dict(split=split, arm=key[0], block_order=key[1], group=key[2], fraction=key[3], probes=len(g) // max(g["query"].nunique(), 1),
                       replies=g.groupby(["case_id", "sample"]).ngroups)
            for query in prompts.QUERIES:
                q = g[g["query"] == query]
                row[f"{query}_right"], row[f"{query}_margin"] = q.right.mean(), q.value.mean()
            rows.append(row)
    return pd.DataFrame(rows)
