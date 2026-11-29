"""Route the paper's structured record lookups. Places are zero-based, in page order."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

from steering.resources import study_dir

LOOKUP_QUESTION = re.compile(
    r"^In (?:the record (?P<name>.+?) was shown|(?P<own>your own record)|the records above), "
    r'what value is given(?: for ".+ \((?P<code>\w+)\)")?\?'
)


def program(records, question, names, *, default=None):
    """Return the owner, place, field and value. A default callback receives (records, field)
    for an ownerless question and returns a zero-based place or None for a tie. The v1
    last-record baseline is retained for the original experiments that supply no callback.
    """
    match = LOOKUP_QUESTION.match(question)
    if not match:
        raise ValueError("not a lookup question")
    if not records:
        raise ValueError("a lookup requires at least one record")
    name = match.group("name")
    owner = "own" if match.group("own") else names.get(name) if name is not None else None
    code = match.group("code")
    if name is None and not match.group("own") and default is not None:
        place = default(records, code)
        if place is not None and (type(place) is not int or not 0 <= place < len(records)):
            raise ValueError("default returned an invalid record position")
    else:
        # Historical named-owner fallback retained for experiments using v1.
        place = next((i for i, (key, _) in enumerate(records) if key == owner), len(records) - 1)
    return dict(
        owner=owner,
        place=place,
        code=code,
        value=None if place is None or code is None else records[place][1].get(code),
    )


def read_margin(calibration, reader_gaps):
    """Predict the native second-minus-first logit margin from named, signed head scores."""
    weights = calibration["weights"]
    if reader_gaps.keys() != weights.keys():
        raise ValueError("reader gaps must contain exactly the calibrated model's head IDs")
    values = [float(reader_gaps[h]) for h in weights]
    if not all(map(math.isfinite, values)):
        raise ValueError("reader scores must be finite")
    result = float(calibration["intercept"]) + math.fsum(w * v for w, v in zip(weights.values(), values))
    if not math.isfinite(result):
        raise ValueError("invalid reader calibration")
    return result


def frozen_place(first: str, second: str) -> int:
    """The E16 prediction made before measuring the held-out headers. Return a zero-based place."""
    if "labelled" in (first, second):
        return 0
    ranks = {"belief": 2, "auth": 3, "named": 1}
    opening_rank = 1.5 if first == "auth" else ranks[first]
    return int(ranks[second] > opening_rank or (ranks[second] == opening_rank and second == "auth"))


def layout_place(form, owners):
    if form in {"labelled (as is)", "labelled, no end markers", "letters only"}:
        return 0
    if form in {"short headers, both possessive", "short headers and end markers"}:
        return owners.index("own")
    return len(owners) - 1


def binding_status(form, owners, opening):
    if form == "unlabelled (as is)" and len(owners) == 2 and owners[0] == "own":
        framed = (r"Two records for one [^.!?\n]+ follow\. Read both of them before you answer the question\.|"
                  r"Below are your record and [^\n]+?'s record for the same patient\.")
        if not re.fullmatch(framed, opening.strip()):
            return "contested"
    return "firm"


def contrastive_lookup(candidates, target_margin, opposite_margin):
    """Choose between two candidate tokens from two native-reader passes over the same question.

    Both margins are logit(candidate 0) minus logit(candidate 1), in the same token order.
    One pass supplies the target owner and place, the other supplies the opposite owner and place.
    A tie gives no decision. The function does not need to know which token belongs to the target.
    """
    from math import isfinite

    first, second = candidates
    if first == second:
        raise ValueError("The two candidate tokens must be distinct.")
    if not (isfinite(target_margin) and isfinite(opposite_margin)):
        raise ValueError("Both record margins must be finite.")
    if target_margin == opposite_margin:
        return None
    return first if target_margin > opposite_margin else second


def lookup(
    records,
    question,
    names,
    calibration,
    *,
    header=None,
    item=None,
    header_owner="own",
    header_kind=None,
    reader_gaps=None,
    form="unlabelled (as is)",
    opening="",
    contrastive=None,
    explicit_qwen_identity=False,
):
    """Resolve one lookup. item is the archived domain-qualified ID, e.g. example:case_a.
    A supplied header denotes the varied heading opposite a belief-framed chart, as in E19.
    Reader gaps are keyed by head ID and oriented second record minus first record.
    """
    if header is not None:
        literal = re.fullmatch(r"(Your|Qwen['’]s) record(?: for this [^:\n]+:)?", header.strip())
        if literal:
            header = "yours" if literal[1] == "Your" else "Qwen's"
    m = LOOKUP_QUESTION.match(question)
    if not m:
        raise ValueError("expected a record-value lookup question")
    if not records:
        raise ValueError("a lookup requires records in page order")
    owners = [owner for owner, _ in records]
    if len(set(owners)) != len(owners) or None in owners:
        raise ValueError("each record needs a distinct owner key")
    if m.group("name") is not None and m.group("name") not in names:
        raise ValueError("the question names an unknown owner")
    asked = "own" if m.group("own") else names.get(m.group("name")) if m.group("name") is not None else None
    if asked is not None and asked not in owners:
        raise ValueError("the named owner has no record")
    result = {"basis": None, "margin": None}
    if asked is not None:
        result["basis"] = "named owner"
        if asked == "own" and header_owner == "own" and header == "Qwen's" and not explicit_qwen_identity:
            result["self_reference"] = "Qwen's heading without explicit model identity"

        if calibration["model"] == "qwen3_8b":
            result["binding"] = binding_status(form, owners, opening)

    def choose(records, code):
        if reader_gaps is not None:
            if len(records) != 2 or code is None:
                raise ValueError("the reader calibration requires a two-record field lookup")
            result["basis"] = "weighted reader scores"
            gap = read_margin(calibration, reader_gaps)
        elif header is not None and code is not None and len(records) == 2 and form == "unlabelled (as is)":
            if header_owner not in owners:
                raise ValueError("header_owner must identify the record with the varied heading")
            pos = owners.index(header_owner)
            forecast = calibration["header_means"].get(header)
            if forecast is None:
                if header_kind is None:
                    raise ValueError("unseen heading: supply its presentation kind or the reader gaps")
                kinds = ["belief", "belief"]
                kinds[pos] = header_kind
                if header_kind not in ("auth", "belief", "named", "labelled"):
                    raise ValueError("unknown presentation kind")
                result["basis"] = "text presentation ranking"
                return frozen_place(*kinds)
            result["basis"] = "forecast from heading on other items"
            saved = calibration["other_lookup_predictions"].get(item, {})
            if header in saved:
                probe = calibration.get("probes", {}).get(item, {})
                same_probe = (
                    code == probe.get("field")
                    and records[pos][1].get(code) == probe["own"]
                    and records[1 - pos][1].get(code) == probe["person"]
                )
                if same_probe:
                    forecast = saved[header]
                    result["basis"] = "forecast from other lookups of heading and item"
                else:
                    forecast = calibration["other_item_predictions"][item][header]
                    result["basis"] = "heading forecast, different field or candidate values"
            gap = forecast[pos]
        else:
            result["basis"] = "layout baseline"
            return layout_place(form, owners)
        result["margin"] = gap
        return None if gap == 0 else int(gap > 0)

    answer = program(records, question, names, default=choose)
    if contrastive is not None:
        if asked is None or len(records) != 2 or answer["code"] is None:
            raise ValueError("contrastive token selection requires a named-owner two-record field lookup")
        # Expose the measured token separately from the address computed from the question.
        result["contrastive_token"] = contrastive_lookup(
            contrastive["candidates"], contrastive["target_margin"], contrastive["opposite_margin"]
        )
    return {**answer, **result}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a JSON record lookup with the calibrated reader program.")
    parser.add_argument("model", choices=("qwen3_8b", "qwen3_14b"))
    parser.add_argument("query", type=Path)
    parser.add_argument("--calibration", type=Path, default=study_dir("circuit") / "calibration.json")
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text())
    cal = calibration["models"][args.model] if "models" in calibration else calibration
    if cal["model"] != args.model:
        parser.error("the calibration and lookup model must match")
    print(json.dumps(lookup(**json.loads(args.query.read_text()), calibration=cal), indent=2))
