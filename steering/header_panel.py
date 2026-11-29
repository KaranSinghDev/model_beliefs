"""The two-record CKD and invented panels used for header and record-key experiments."""

import json
import re
from functools import lru_cache

import pandas as pd

from belief_leakage import binding, config
from steering.header_hooks import DATA

FIELD = re.compile(r"^(.*) \((\w+)\) is (.*)\.$")
OTHER_NAMES = ("Ines", "Bruno", "Yara", "Oskar", "Hana")


@lru_cache
def load_panel(name):
    return json.loads((DATA / f"{name}.json").read_text())


@lru_cache
def patients():
    frame = pd.read_csv(
        config.DATASETS / "ckd_second_order_v3/ckd_second_order_v3.csv.gz", dtype=str, keep_default_na=False
    )
    return (
        frame.query("setting == 'false' and case == 'C' and question_id == 'probability'")
        .drop_duplicates("item_id")
        .set_index("item_id")
    )


def cohort(split="test", limit=24):
    halves = binding.patient_split(20261111)
    return sorted(halves.index[halves.eq(split)])[:limit]


def record_blocks(domain, item, person_first, header, person_header="sentence"):
    """Return the records in page order, asked field, values in page order and person's name."""
    order = "person_first" if person_first else "own_first"
    if domain == "CKD":
        row = patients().loc[item]
        name, thing = row.person_name, "patient"
        prompt = binding.transform(row.prompt, "false_neutral", order, "C")
        blocks = prompt.split("\n\nWhat probability", 1)[0].split("\n\n")
        labels = [block.splitlines()[1:] for block in blocks]
        changed = re.findall(r"(\w[\w ]*?):", row.changed_facts)[0].split()[0].lower()
        # The archived panel picks the first changed field in the release description.
        lines = [
            next(FIELD.fullmatch(line) for line in block if changed in line.lower() and FIELD.fullmatch(line))
            for block in labels
        ]
        field = tuple(lines[0].groups()[:2])
        values = [match[3] for match in lines]
    else:
        invented = load_panel("invented_panel")
        entry = invented["items"][item]
        name, thing, field = entry["name"], entry["thing"], tuple(entry["field"])
        key = "unlabelled (as is)|" + ("PERSON first" if person_first else "own first")
        perms = entry["perms"][invented["pkeys"].index(key)].split(".")
        labels, values = [], []
        for role in ("a", "own") if person_first else ("own", "a"):
            perm = perms[int(role == "own")]
            fields = [entry[role][int(c, 36)] for c in perm]
            labels.append([f"{label} ({code}) is {value}." for label, code, value in fields])
            values.append(next(v for _, code, v in fields if code == field[1]))
    other = next(n for n in OTHER_NAMES if n != name)
    forms = {
        **load_panel("wordings"),
        "label X": "Record X ({name}'s record). {name} has only this record for this {thing} and accepts its contents as accurate:",
        "label Y": "Record Y (your record):",
        "label Y other": "Record Y ({name}'s record):",
    }
    heads = [forms[person_header].format(name=name, thing=thing), forms[header].format(name=other, thing=thing)]
    if not person_first:
        heads.reverse()
    return "\n\n".join("\n".join([head, *lines]) for head, lines in zip(heads, labels)), field, *values, name


def spans(tok, text, pieces):
    offsets = tok(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    return {
        name: [i for i, (x, y) in enumerate(offsets) if x < end and y > start]
        for name, (start, end) in pieces.items()
    }


def items(limit=None, ckd=24):
    return [("CKD", p) for p in cohort(limit=ckd)[:limit]] + [("invented", k) for k in range(24)[:limit]]


def lookup(model, domain, item, order, header, *, query=None, opening="", person_header="sentence"):
    from steering.program import ask

    recs, field, first, second, name = record_blocks(domain, item, order, header, person_header)
    if opening:
        thing = "patient" if domain == "CKD" else load_panel("invented_panel")["items"][item]["thing"]
        recs = opening.format(thing=thing) + "\n\n" + recs
    question = ask(query, field)
    text = model.text(recs + "\n\n" + question)
    blocks = recs.split("\n\n")[-2:]
    ranges = {}
    for slot, block in enumerate(blocks, 1):
        start = text.index(block)
        boundary = text.index("\n", start)
        ranges[f"h{slot}"] = start, boundary
        ranges[f"l{slot}"] = boundary + 1, start + len(block)
        last = block.rsplit("\n", 1)[-1]
        ranges[f"last{slot}"] = start + len(block) - len(last), start + len(block)
        for line in block.splitlines()[1:]:
            match = FIELD.fullmatch(line)
            if match and match[2] == field[1]:
                a = start + block.index(line)
                ranges[f"val{slot}"] = a + match.start(3), a + match.end(3)
                ranges[f"line{slot}"] = a, a + len(line)
    start = text.rindex(question)
    ranges["question"] = start, start + len(question)
    name = f'"{field[0]} ({field[1]})"'
    start_field = text.index(name, start)
    ranges["fieldname"] = start_field, start_field + len(name)
    if query:
        start_phrase = text.index(query, start)
        ranges["phrase"] = start_phrase, start_phrase + len(query)
        after = "what value is given for"
        ranges["after"] = start_phrase + len(query), text.index(after, start_phrase) + len(after)
    return text, first, second, spans(model.tok, text, ranges)
