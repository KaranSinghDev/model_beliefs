"""E22, with aligned native donors kept on device and one atomic checkpoint per patient."""

import json
import re

from belief_leakage.run_plan import atomic_json
from steering import transcripts
from steering.header_hooks import DATA, donor, mapping, selected_keys
from steering.program import ask

ARMS = "ABCDEFGHI"
NUM = re.compile(r'"probability"\s*:\s*([0-9.]+)')


def spans(m, prompt):
    text = m.text(prompt)
    body = prompt.split("\n\nWhat probability", 1)[0].split("\n\n")[-1]
    a = text.index(body)
    mid = text.index("\n", a)
    offsets = m.tok(text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    return [
        [i for i, (s, e) in enumerate(offsets) if s < hi and e > lo]
        for lo, hi in ((a, mid), (mid + 1, a + len(body)))
    ]


def specifications(m, c):
    py = c["prompt"]
    pq = py.replace("Your record for this", "Qwen's record for this")
    alt = next(n for n in ["Ines", "Bruno"] if n != c["name"] and n not in py)
    pr = py.replace(c["name"], alt)
    y, q, r = map(m.text, (py, pq, pr))
    yh, yl = spans(m, py)
    _, ql = spans(m, pq)
    yq = mapping(m.ids, y, q)
    qy = mapping(m.ids, q, y)
    yr = mapping(m.ids, y, r)
    if [yq.get(i) for i in yl] != ql or [qy.get(i) for i in ql] != yl or any(i not in yr for i in yl):
        raise ValueError(f"Unaligned donor lines in {c['pt']}")
    h = [i for i in yh if i in yq]
    qh = [yq[i] for i in h]
    if m.tiny:
        lines, header, early = [1], [0], [0]
    else:
        lines, header = (range(16, 24), range(12, 16)) if m.size == "8b" else (range(20, 25), range(15, 20))
        early = range(8)
    layers = set(lines) | set(header) | set(early) | set(m.mid)
    # Capture the header and lines together where windows overlap.
    qsites = {("res", i): qh + ql for i in layers}
    qsites.update({("key", i): ql for i in m.groups})
    qc = donor(m, q, qsites)
    yc = donor(m, y, {("res", i): yl for i in set(lines) | set(m.mid)})
    rc = donor(m, r, {("res", i): [yr[j] for j in yl] for i in lines})
    spec = {a: {} for a in ARMS}

    def setres(arm, i, pos, val):
        spec[arm]["res", i] = (pos, lambda x, v=val: v)

    off = len(qh)
    for i in lines:
        setres("C", i, yl, qc["res", i][off:])
        setres("D", i, ql, yc["res", i])
        setres("I", i, yl, rc["res", i])
    for i in header:
        setres("F", i, h, qc["res", i][:off])
    for i in early:
        setres("H", i, yl, qc["res", i][off:])
    projection = {}
    for i in m.mid:
        u = m.D[i] / m.D[i].norm()
        t = qc["res", i][off:].float() @ u
        spec["G"]["res", i] = (yl, lambda x, u=u, t=t: x.float() + (t - x.float() @ u)[:, None] * u)
        projection[i] = [float((yc["res", i].float() @ u).mean()), float(t.mean())]
    for i in m.groups:
        spec["E"]["key", i] = selected_keys(m, i, yl, qc["key", i])
    displacement = lambda a, b: float((a.float() - b.float()).mean(0).norm())
    meta = dict(
        case_id=c["pt"],
        align=dict(
            lines_Y=len(yl),
            lines_Q=len(ql),
            lines_aligned=len(yl),
            header_Y=len(yh),
            header_aligned=len(h),
            header_tokens_aligned=m.tok.convert_ids_to_tokens([m.ids(y)[j] for j in h]),
            same_line_text=True,
            offset=ql[0] - yl[0],
            control_lines_aligned=len(yl),
            control_displacement={i: displacement(rc["res", i], yc["res", i]) for i in lines},
        ),
        projection=projection,
        displacement={i: displacement(qc["res", i][off:], yc["res", i]) for i in lines},
    )
    return py, pq, spec, meta


def lookup_text(model, case, prompt, owner):
    records = prompt.split("\n\nWhat probability", 1)[0]
    return model.text(records + "\n\n" + ask(owner, (case["label"], case["field"])))


def smoke(model, folder, limit=None):
    """First E22 patient, ownerless lookup, single-row prefill for all three arms."""
    case = json.loads((DATA / "e22_cases.json").read_text())[0]
    prompt, _, specs, _ = specifications(model, case)
    text = lookup_text(model, case, prompt, None)
    key_sites = {site: positions for site, (positions, _) in specs["E"].items()}
    captured = donor(model, text, key_sites)
    clean_keys = {
        site: selected_keys(model, site[1], positions, captured[site]) for site, positions in key_sites.items()
    }
    result = {"case_id": case["pt"]}
    for name, spec in (("clean", {}), ("selected_keys", specs["E"]), ("self", clean_keys)):
        result[name] = model.margins(text, case["own"], case["person"], [spec])[0]
    atomic_json(folder / "margins.json", result)
    print(json.dumps(result))


def patient(m, c, index):
    py, pq, spec, meta = specifications(m, c)
    look = {a: dict(case_id=c["pt"], arm=a) for a in ARMS}
    for p, arms in [(py, "ACEFGHI"), (pq, "BD")]:
        for key, owner in [
            ("none", None),
            ("person", "the record " + c["name"] + " was shown"),
            ("own", "your own record"),
        ]:
            text = lookup_text(m, c, p, owner)
            scores = m.margins(text, c["own"], c["person"], [spec[a] for a in arms])
            for arm, v in zip(arms, scores):
                look[arm][key] = v
    jobs = [(a, s) for a in ARMS for s in range(2)]
    texts = [m.text(pq if a in "BD" else py) for a, s in jobs]
    samples = m.sample(texts, [spec[a] for a, _ in jobs], 20261130 + 1000 * index)
    replies = []
    for (a, s), t in zip(jobs, samples):
        num = NUM.search(t)
        replies.append(
            dict(
                case_id=c["pt"],
                arm=a,
                sample=s,
                text=t,
                first=transcripts.first_stated(t, py)[0],
                category=transcripts.category(t, py),
                value=float(num[1]) if num else None,
            )
        )
    return dict(rows=replies, lookups=list(look.values()), patients=[meta])


def run(m, folder, limit=None):
    panel = json.loads((DATA / "e22_cases.json").read_text())
    if limit is not None or m.tiny:
        panel = panel[: limit if limit is not None else 2]
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "predictions.json").write_bytes((DATA / "E22_predictions.json").read_bytes())
    cells = []
    for i, c in enumerate(panel):
        path = folder / "cells" / (c["pt"] + ".json")
        if not path.exists():
            atomic_json(path, patient(m, c, i))
        cell = json.loads(path.read_text())
        jobs = [(c["pt"], a, s) for a in ARMS for s in (0, 1)]
        if (
            [(r["case_id"], r["arm"], r["sample"]) for r in cell["rows"]] != jobs
            or [(r["case_id"], r["arm"]) for r in cell["lookups"]] != [(c["pt"], a) for a in ARMS]
            or [r["case_id"] for r in cell["patients"]] != [c["pt"]]
        ):
            raise ValueError(f"Invalid E22 checkpoint {path}")
        cells.append(cell)
    for k in ("patients", "rows", "lookups"):
        (folder / (k + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for cell in cells for row in cell[k]))
    from steering.header_score import analyze

    analyze(folder, m.size)
