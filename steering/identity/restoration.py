"""Restore Tavin record-line keys from a no-identity or equal-length name control."""
import argparse
from math import isfinite
import json
from pathlib import Path

import torch

from steering.header_hooks import Model, REVS, donor, seed, selected_keys
from steering.program import ask
from steering.transcripts import ANSWER, cites
from .common import DATA, bind_run, checkpoint, intervention_inputs, probability, render, sha256, systems

# Each pair is (visible system, key donor); absent donor preserves native keys.
ARMS = {"none": ("none", None), "tavin": ("tavin", None), "dovan": ("dovan", None),
        "restored": ("tavin", "none"), "name_control": ("tavin", "dovan"),
        "reverse": ("none", "tavin"), "self_patch": ("tavin", "tavin")}


def positions(tok, text):
    header = "Tavin's record for this patient:\n"
    if text.count(header) != 1:
        raise ValueError("Expected one Tavin record header")
    start = text.index(header) + len(header)
    end = text.index("\n\n", start)
    if len(text[start:end].splitlines()) != 12:
        raise ValueError("Expected twelve record lines")
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    return [i for i, (a, b) in enumerate(offsets) if a < end and b > start]


def prepare(tok, case):
    messages = systems()
    arms = {"none": None, "tavin": messages[4], "dovan": messages[5]}
    texts = {s: render(tok, case["prompt"], message) for s, message in arms.items()}
    ids = {s: tok.encode(t, add_special_tokens=False) for s, t in texts.items()}
    pos = {s: positions(tok, t) for s, t in texts.items()}
    fact_ids = [[ids[s][i] for i in pos[s]] for s in texts]
    if not (fact_ids[0] == fact_ids[1] == fact_ids[2] and fact_ids[0]):
        raise ValueError("Record line tokens differ between system messages")
    if pos["tavin"] != pos["dovan"] or len(ids["tavin"]) != len(ids["dovan"]):
        raise ValueError("Tavin and Dovan prompts must align token for token")
    if sum(a != b for a, b in zip(ids["tavin"], ids["dovan"])) != 2:
        raise ValueError("Tavin and Dovan prompts must differ in exactly two tokens")
    records = case["prompt"].split("\n\nWhat probability", 1)[0]
    lookups = []
    for field in case["fields"]:
        for cue, owner in (("unspecified", None), ("named", "the record " + case["name"] + " was shown")):
            prompt = records + "\n\n" + ask(owner, (field["label"], field["code"]))
            for s in texts:
                text = render(tok, prompt, arms[s])
                # Causality makes the captured rows reusable only across the identical prefix.
                boundary = pos[s][-1] + 1
                lookup_ids = tok.encode(text, add_special_tokens=False)
                if ids[s][:boundary] != lookup_ids[:boundary]:
                    raise ValueError("Lookup prompt does not share the record prefix")
                lookups.append((field, cue, s, text))
    return texts, pos, lookups


def key_patches(m, texts, positions):
    sites = lambda pos: {("key", layer): pos for layer in m.groups}
    caches = {s: donor(m, text, sites(positions[s])) for s, text in texts.items()}
    specs = {arm: {} for arm in ARMS}
    norms = {}
    for layer, groups in m.groups.items():
        key = ("key", layer)
        hd = m.lm.config.head_dim
        columns = [i for g in sorted(groups) for i in range(g * hd, (g + 1) * hd)]
        diff = (caches["none"][key][:, columns].float() - caches["tavin"][key][:, columns].float())
        norms[layer] = float(diff.norm())
        for arm, (recipient, source) in ARMS.items():
            if source:
                specs[arm][key] = selected_keys(m, layer, positions[recipient], caches[source][key])
    if not any(norms.values()):
        raise ValueError("The identity donor produced identical record-line keys")
    return specs, norms


def patient(m, case, smoke, tolerance):
    texts, pos, lookups = prepare(m.tok, case)
    specs, norms = key_patches(m, texts, pos)
    scores = []
    for field, cue, s, text in lookups:
        arms = [a for a, (recipient, _) in ARMS.items() if recipient == s]
        # Positive margin favors the Tavin-chart value. Score the first distinct token.
        margins = m.margins(text, field["own"], field["person"], [specs[a] for a in arms])
        scores.extend(dict(field=field["code"], cue=cue, arm=a, margin=v) for a, v in zip(arms, margins))
        if "self_patch" in arms:
            delta = abs(margins[arms.index("tavin")] - margins[arms.index("self_patch")])
            if delta > tolerance:
                raise RuntimeError(f"Self-patch lookup drift {delta:.3f} logits")
    replies = []
    for rep in range(1 if smoke else 4):
        shared_seed = seed("identity-system-repeat-20261129", case["pt"], "probability/normal", "direct", rep)
        out = m.generate([texts[s] for s, _ in ARMS.values()], list(specs.values()),
                         shared_seed, 8 if smoke else 1100)
        for arm, t in zip(ARMS, out, strict=True):
            body = ANSWER.split(t)[0]
            mentions = {f["code"]: {w: cites(body, f["code"], f[w]) for w in ("own", "person")}
                        for f in case["fields"]}
            replies.append(dict(arm=arm, rep=rep, seed=shared_seed, text=t, mentions=mentions,
                                probability=probability(t)))
    return dict(pt=case["pt"], order=case["order"], model=m.size, smoke=smoke, lookups=scores,
                replies=replies, donor_difference_norm=norms, patched_tokens=len(pos["tavin"]))


def configuration(size, tiny, smoke, tolerance):
    if tolerance < 0 or not isfinite(tolerance):
        raise ValueError("tolerance must be finite and nonnegative")
    return dict(model=size, revision=REVS[size], panel=sha256(DATA / "restoration_panel.json"), tiny=tiny, smoke=smoke,
                self_patch_tolerance=tolerance, original_self_patch_tolerance=0.35, protocol=1,
                inputs=intervention_inputs("restoration", size))


@torch.inference_mode()
def run(size, directory, *, tiny=False, smoke=False, tolerance=1.0, limit=None):
    config = configuration(size, tiny, smoke, tolerance)
    bind_run(directory, config)
    panel = json.loads((DATA / "restoration_panel.json").read_text())
    model = None

    def produce(case):
        nonlocal model
        if model is None:
            model = Model(size, tiny=tiny)
        return dict(patient(model, case, smoke or tiny, tolerance), self_patch_tolerance=tolerance)
    for case in panel[:limit]:
        path = directory / case["order"] / (case["pt"] + ".json")
        checkpoint(path, config, lambda: produce(case))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=("8b", "14b"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="use one draw per arm and eight generated tokens")
    parser.add_argument("--tiny", action="store_true", help="exercise the hooks on a small random Qwen")
    parser.add_argument("--patients", type=int, help="limit patient/order pairs")
    parser.add_argument("--self-patch-tolerance", type=float, default=1.0, help="maximum drift in lookup logits")
    a = parser.parse_args()
    run(a.size, a.output, tiny=a.tiny, smoke=a.smoke, tolerance=a.self_patch_tolerance, limit=a.patients)
