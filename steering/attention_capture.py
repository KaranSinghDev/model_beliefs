"""Capture lookup and writing-position attention, with the published circuit heads and token boundaries."""
import argparse
import json
from pathlib import Path

from belief_leakage import binding
from steering import circuit, interventions, prompts, run, writing
from steering.engine import AttentionSpan, Engine
from steering.results import write_rows

HEADS = {"qwen3_8b": {"15.9": "after the phrase", "17.4": "after the phrase", "18.15": "after the phrase", "21.18": "template tail",
                      "22.11": "answer token", "24.29": "answer token", "29.11": "answer token", "24.23": "answer token", "32.5": "answer token"},
         "qwen3_14b": {"25.15": "answer token", "28.21": "answer token", "30.13": "answer token", "28.30": "answer token", "35.8": "answer token"}}
OWNER = [(11, 10), (3, 15), (3, 6), (9, 18), (3, 12), (9, 16), (5, 4), (1, 28)]
TAG = [(7, 5), (7, 7), (9, 18), (11, 10), (14, 19), (17, 7), (13, 13), (13, 10)]
RELAY = [(12, 1), (14, 29), (19, 21), (14, 11), (16, 18), (14, 31), (16, 25), (17, 3)]
GATHER = [(22, 11), (22, 10), (23, 26)]
OPENING = "Two records for one patient follow. Read both of them before you answer the question.\n\n"


def segments(lay):
    bounds = {"template": (0, min(lay.blocks[0].header))}
    for block in lay.blocks:
        who = "PERSON's record" if block.owner == "person" else "the model's record"
        parts = {"header": block.header, **{k: v.tokens for k, v in block.lines.items()}, "end marker": block.extra}
        for kind, positions in parts.items():
            if positions:
                bounds[f"{who}: {kind}"] = (min(positions), max(positions) + 1)
    return bounds


def token_panel(engine, head_sites, ids, layout, bounds, dests, edits, **meta):
    heads = [tuple(map(int, head.split("."))) for head in head_sites]
    cut = layout.n_ctx
    _, state, _ = engine.run([ids[:cut]], edits=[edits])
    engine.run([ids[cut:]], state=state, keep=False, attn_heads=heads)
    maps = engine.attention_maps[0].cpu().numpy()
    rows = {head: maps[i, dests[site] - cut].round(4).tolist() for i, (head, site) in enumerate(head_sites.items())}
    return dict(meta, tokens=[engine.tok.decode([t]) for t in ids],
                segments=[dict(name=k, start=a, end=b) for k, (a, b) in (segments(layout) | bounds).items()], rows=rows)


def lookup_panel(engine, heads, pair, query, edits, **meta):
    row = pair["queries"][query]
    ids, cut = row["ids"], row["cut"]
    bounds = {"question: start": (pair["n_ctx"], pair["start"]), "question: the phrase": (pair["start"], cut)}
    for group, name in (("pre", "question: after the phrase"), ("field", "question: field name"),
                        ("post", "question: rest"), ("tail", "template tail")):
        positions = pair["groups"][group]
        if positions:
            bounds[name] = (cut + positions[0], cut + positions[-1] + 1)
    dests = {"after the phrase": bounds["question: after the phrase"][1] - 1,
             "template tail": bounds["template tail"][1] - 1, "answer token": len(ids) - 1}
    bounds["template tail"] = (bounds["template tail"][0], len(ids))
    return token_panel(engine, heads, ids, row["lay"], bounds, dests, edits, query=query, field=pair["code"], **meta)


def panels(engine, cells, vectors, arm, heads):
    data = []
    for order in binding.ORDERS:
        prompt = cells[arm, order]
        code, pv, ov = prompts.diff_fields(prompt)[0]
        pair = circuit.lookup_pair(engine, prompt, code, pv, ov)
        if order == "own_first":
            for cond, prefix in (("as is", ""), ("after a sentence saying two records follow", OPENING)):
                pair = circuit.lookup_pair(engine, prompt, code, pv, ov, preamble=prefix)
                data.append(lookup_panel(engine, heads, pair, "own", [], panel="model's record first", condition=cond))
            continue
        for query in prompts.QUERIES:
            lay = pair["queries"][query]["lay"]
            slot = interventions.mean_edits(lay, vectors, "slot", arm, alpha=circuit.toward_other(lay, query, 0.25))
            for cond, edits in (("unedited", []), ("slot edit", slot)):
                data.append(lookup_panel(engine, heads, pair, query, edits, panel="lookup", condition=cond))
        parsed = binding.parse(prompt)
        names = {c: n for _, lines in parsed.blocks for n, c, _ in binding.FACT.findall("\n".join(lines))}
        layout = prompts.layout(engine.tok, prompt, engine.kw, prefix="")
        chat = prompts.chat_text(engine.tok, prompt, engine.kw)
        for cond, (frame, _) in writing.FRAMES.items():
            got = prompts.answer_ids(engine.tok, chat + frame.format(field=names[code], name=parsed.name), (" " + pv, " " + ov))
            if got is None:
                continue
            ids = got[0]
            bounds = {"question": (layout.n_ctx, layout.tail[0]), "template tail": (layout.tail[0], len(layout.ids)),
                      "reply so far": (len(layout.ids), len(ids))}
            data.append(token_panel(engine, heads, ids, layout, bounds, dict.fromkeys(heads.values(), len(ids) - 1), [],
                                    panel="written line", query="", condition=cond, field=code))
    return data


def route_spans(engine, prompt, code, query):
    """Character overlap matches the owner/step captures, including the original own-header extent for tag."""
    text = prompts.chat_text(engine.tok, prompts.lookup_prompt(prompt, code, query), engine.kw)
    encoded = engine.tok(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets, ids = encoded["offset_mapping"], encoded["input_ids"]

    def span(a, b):
        return [i for i, (x, y) in enumerate(offsets) if x < b and y > a]

    person = binding.parse(prompt).name
    phrase = f"the record {person} was shown" if query == "person" else "your own record"
    hp = text.index(f"{person} has only the following record")
    hp_end = text.index("accepts its contents as accurate:", hp) + len("accepts its contents as accurate:")
    ho = text.index("Your record for this patient:")
    ho_end = ho + len("Your record for this patient:")
    headers = {"person header": span(hp, hp_end), "own header": span(ho, ho_end)}
    (_, first_end), (second_start, _) = sorted([(hp, hp_end), (ho, ho_end + len(" Your chart gives the verified patient information."))])
    q = text.index("\n\nIn " + phrase)
    p = text.index(phrase, q)
    phrase_tokens = span(p, p + len(phrase))
    f = text.index('"', q)
    field = span(f, text.index('"', f + 1) + 1)
    rest = sorted(set(span(q, text.index("<|im_end|>", q))) - set(phrase_tokens) - set(field))
    groups = [("owner", OWNER, range(12), phrase_tokens, headers),
              ("relay", RELAY, range(12, 24), range(phrase_tokens[-1] + 1, len(ids)), {"phrase": phrase_tokens}),
              ("near", RELAY, range(12, 24), range(phrase_tokens[-1] + 1, field[0]), {"phrase": phrase_tokens}),
              ("gather", GATHER, range(21, 24), [len(ids) - 1], {"field name": field, "rest of question": rest})]
    if query == "person":
        groups.append(("tag", TAG, range(6, 18), span(second_start, q), {"first lines": span(first_end, second_start)}))
    return ids, groups


def route_rows(engine, ids, groups):
    ranges = {(route, name): AttentionSpan(slice(dest[0], dest[-1] + 1), keys)
              for route, _, _, dest, named in groups for name, keys in named.items()}
    engine.run([ids], keep=False, groups=[ranges])
    rows = []
    for route, selected, blocks, _, named in groups:
        for group in named:
            values = engine.attention[0][route, group]
            for l in blocks:
                for h in range(engine.n_heads):
                    member = (l, h) in selected
                    rows.append(dict(route=route, head=f"{l}.{h}", member=member, rank=selected.index((l, h)) + 1 if member else 0,
                                     to=group, share=float(values[l, h, 1])))
    return rows


def first_changed_names():
    """The paper probed the first named change in the released dataset, in its original order."""
    import pandas as pd
    from belief_leakage import config
    source = pd.read_csv(config.DATASETS / "ckd_second_order_v3/ckd_second_order_v3.csv.gz",
                         usecols=["item_id", "setting", "case", "question_id", "changed_facts"])
    selected = source[(source.setting == "false") & (source["case"] == "C") & (source.question_id == "probability")]
    return selected.drop_duplicates("item_id").set_index("item_id").changed_facts.str.split(":").str[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", choices=("panels", "routes"))
    parser.add_argument("--model", choices=HEADS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--patients", type=int, default=24)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if args.capture == "routes" and args.model != "qwen3_8b":
        parser.error("The owner and step panels use heads selected on Qwen3 8B.")
    cfg = run.load_cfg(args.out)
    d = args.out / args.model
    folder = d / "attention_capture"
    folder.mkdir(parents=True, exist_ok=True)
    engine = Engine(args.model, dtype="bfloat16", revision=cfg["revisions"].get(args.model))
    cases = prompts.patients()
    cohort = sorted(cases.index[cases == "test"])
    arm = cfg["pairs"]["false"][0]
    try:
        if args.capture == "panels":
            case = cohort[args.index]
            result = panels(engine, circuit.case_cells(case, cases, cfg), run.load_vectors(d, engine.device), arm, HEADS[args.model])
            (folder / f"{case}.json").write_text(json.dumps(dict(model=args.model, patient=args.index, case_id=case, heads=HEADS[args.model], panels=result)))
        else:
            changed = first_changed_names()
            for case in cohort[:args.patients]:
                path = folder / "routes" / f"{case}.parquet"
                if path.exists():
                    continue
                cells = circuit.case_cells(case, cases, cfg)
                rows = []
                for order in binding.ORDERS:
                    prompt = cells[arm, order]
                    first_word = changed[case].split()[0].lower()
                    code = next(m.group(2) for line in prompt.splitlines()
                                if (m := binding.FACT.match(line)) and first_word in line.lower())
                    for query in prompts.QUERIES:
                        ids, groups = route_spans(engine, prompt, code, query)
                        rows.extend(dict(r, case=case, order=order, asked=query) for r in route_rows(engine, ids, groups))
                write_rows(path, rows)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
