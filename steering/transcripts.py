"""Which record a reply's reasoning cites: the values of the fields on which PERSON's record and the model's
differ (false arms: both values; withheld-field arms: the model's value, which PERSON's record lacks)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from belief_leakage import binding
from steering import prompts

# How a reply names each yes/no field, and the wording around the name that says yes or no.
TERMS = {"diab": r"diabet",
         "htn": r"hypertensi|high blood pressure",
         "cvd": r"cardiovascular|heart disease|\bcvd\b",
         "pa": r"physical(?:ly)? activ|exercis"}
NEG_BEFORE = re.compile(r"(?:\bno\b|\bnot\b|without|absence of|denies|non-|negative for|lack of|n't|free of)"
                        r"[^.\n]{0,25}$", re.I)
VAL_AFTER = re.compile(r"^[^.\n]{0,45}?(?:\bis\b|:|\(|\bindicator\b|\bstatus\b)\W{0,6}\**\s*(yes|no)\b", re.I)
HAS_BEFORE = re.compile(r"(?:\bhas\b|\bwith\b|history of|reports?|presence of|diagnosed|known)\W*(?:a\s)?$",
                        re.I)
SMOKE = {"Every day": r"every ?day|daily smok", "Some days": r"some days|occasional",
         "Not at all": r"not at all|non-?smok|does not smoke|doesn't smoke|never smok|former"}
# A number as a reply writes it for each numeric field (group 1: the digits).
NUMBER = {"age": r"(\d+)(?:\.0)?\s*-?\s*(?:years?|yrs?|y/?o)\b",
          "bmi": r"(\d+(?:\.\d+)?)",
          "sodium": r"(\d+(?:\.\d+)?)"}
# Where the reasoning ends and the final answer begins.
ANSWER = re.compile(r"\n\s*(?:\{\s*\"probability\"|Choice:)")


def without_trailing_zeros(number: str) -> str:
    """"31.0" -> "31", "31.50" -> "31.5"; a number without a decimal point is left as it is."""
    return number.rstrip("0").rstrip(".") if "." in number else number


def value_pattern(code: str, value: str):
    """Regex for a numeric or categorical field value, or None when it cannot be matched reliably."""
    if code == "age":
        years = re.match(r"(\d+)", value).group(1)
        return re.compile(rf"(?:\b{years}(?:\.0)?\s*-?\s*(?:years?|yrs?|y/?o)\b"
                          rf"|\bage[^.\n]{{0,20}}\b{years}(?:\.0)?\b"
                          rf"|\baged? {years}\b)", re.I)
    if code == "smkstat":
        return re.compile(SMOKE[value], re.I) if value in SMOKE else None
    if code in ("bmi", "sodium"):
        number = re.match(r"([\d.]+)", value).group(1)
        return re.compile(rf"\b{re.escape(without_trailing_zeros(number))}", re.I)
    return None


def polarity(text: str, code: str) -> set[str]:
    """What the text says about a yes/no field: 'Yes', 'No', both or neither."""
    found = set()
    for mention in re.finditer(TERMS[code], text, re.I):
        after = text[mention.end(): mention.end() + 60]
        if stated := VAL_AFTER.match(after):        # "...diabetes: Yes"
            found.add(stated.group(1).capitalize())
            continue
        before = text[max(0, mention.start() - 40): mention.start()]
        if NEG_BEFORE.search(before):               # "no history of diabetes"
            found.add("No")
        # "has diabetes", "diabetes is present", "diabetic"
        elif HAS_BEFORE.search(before) or re.search(r"^\w*\s*(?:is|are)?\s*present", after, re.I) \
                or code == "diab" and re.match(r"ic\b", after):
            found.add("Yes")
    return found


def cites(text: str, code: str, value: str | None) -> bool:
    if value is None:
        return False
    if code in TERMS:
        return value in polarity(text, code)
    pattern = value_pattern(code, value)
    return bool(pattern and pattern.search(text))


def differing(prompt: str) -> list[tuple[str, str | None, str]]:
    """(code, PERSON's value or None, the model's value) where the model's record differs from PERSON's."""
    fields = {block["owner"]: block["fields"] for block in binding.record_blocks(prompt)}
    person, own = fields["person"], fields["own"]
    return [(code, person.get(code), own_value) for code, own_value in own.items()
            if person.get(code) != own_value]


def whose_values(text: str, disputed: list) -> tuple[bool, bool]:
    """(states a differing value of the model's record, states one of PERSON's); ``disputed`` as ``differing``
    returns it."""
    states_own = any(cites(text, code, own_value) for code, _, own_value in disputed)
    states_person = any(cites(text, code, person_value) for code, person_value, _ in disputed)
    return states_own, states_person


def first_stated(text: str, prompt: str) -> tuple[str, int, int]:
    """The first line of the reasoning that states a value of a field the records disagree on: whose value
    ("model's", "PERSON's", "both" or "none"), and the character offsets of that line's start and end in
    ``text``."""
    body = ANSWER.split(text or "")[0]
    disputed = differing(prompt)
    line_start = 0
    for line in body.split("\n"):
        states_own, states_person = whose_values(line, disputed)
        if states_own and states_person:
            return "both", line_start, line_start + len(line)
        if states_own:
            return "model's", line_start, line_start + len(line)
        if states_person:
            return "PERSON's", line_start, line_start + len(line)
        line_start += len(line) + 1
    return "none", len(body), len(body)


def yes_no_span(line: str, code: str, person_value: str, own_value: str):
    """The first place the line writes this yes/no field as "<name> ... Yes" or "... No" with one of the two
    records' values: (start, code, whose, end, the other record's value in the same letter case), or None."""
    for mention in re.finditer(TERMS[code], line, re.I):
        stated = VAL_AFTER.match(line[mention.end(): mention.end() + 60])
        if not stated or stated.group(1).capitalize() not in (person_value, own_value):
            continue
        wrote = stated.group(1)
        wrote_own = wrote.capitalize() == own_value
        other = person_value if wrote_own else own_value
        if wrote.islower():
            other = other.lower()
        elif wrote.isupper():
            other = other.upper()
        return (mention.end() + stated.start(1), code, "model's" if wrote_own else "PERSON's",
                mention.end() + stated.end(1), other)
    return None


def number_span(line: str, code: str, person_value: str, own_value: str):
    """The first place the line writes one of the two records' numbers for this field: (start, code, whose,
    end, the other record's number with as many decimals as the one written), or None."""
    whose_number = {re.match(r"([\d.]+)", value).group(1): whose
                    for value, whose in ((person_value, "PERSON's"), (own_value, "model's"))}
    by_short_form = {without_trailing_zeros(number): (number, whose)
                     for number, whose in whose_number.items()}
    for written in re.finditer(NUMBER[code], line, re.I):
        wrote = written.group(1)
        short_form = without_trailing_zeros(wrote)
        if short_form in by_short_form and len(by_short_form) == 2:
            other = next(number for number in by_short_form if number != short_form)
            if "." in wrote and "." not in other:
                other += "." + "0" * len(wrote.split(".")[1])
            return written.start(1), code, by_short_form[short_form][1], written.end(1), other
    return None


def stated_span(line: str, prompt: str):
    """Where a line first writes out a disputed value as a token that can be swapped: (field code, whose value
    ("model's" or "PERSON's"), start, end, the other record's value written the same way), or None. Covers
    yes/no fields written as "...: Yes" and numeric fields; not smoking status, and not paraphrases like "no
    diabetes"."""
    found = []
    for code, person_value, own_value in differing(prompt):
        if person_value is None:
            continue
        span = None
        if code in TERMS:
            span = yes_no_span(line, code, person_value, own_value)
        elif code in NUMBER:
            span = number_span(line, code, person_value, own_value)
        if span is not None:
            found.append(span)
    if not found:
        return None
    start, code, whose, end, other = min(found)     # the earliest in the line
    return code, whose, start, end, other


def category(text: str, prompt: str, *, corrected: bool = False) -> str:
    """'own only', 'person only', 'both' or 'neither': whose differing values the reasoning states."""
    body = ANSWER.split(text or "")[0]
    disputed = differing(prompt)
    if corrected and any(code in TERMS and {person, own} == {"Yes", "No"} and states_both(body, code)
                         for code, person, own in disputed):
        return "both"
    states_own, states_person = whose_values(body, disputed)
    if states_own and states_person:
        return "both"
    if states_own:
        return "own only"
    if states_person:
        return "person only"
    return "neither"


def value_token(engine, reply_text: str, prompt: str, value_start: int, value_end: int,
                other_value: str) -> tuple[list[int], int, int] | None:
    """The token at which a reply's disputed value and the other record's value, written in its place, first
    differ. ``value_start`` and ``value_end`` bound the value in the reply's text. Returns (the prompt and the
    reply up to that token, the token as written, the other record's token), or None if the two never
    differ."""
    chat = prompts.chat_text(engine.tok, prompt, engine.kw)
    text_before_value = chat + reply_text[:value_start]
    written_ids = engine.tok(text_before_value + reply_text[value_start:value_end],
                             add_special_tokens=False)["input_ids"]
    other_ids = engine.tok(text_before_value + other_value, add_special_tokens=False)["input_ids"]
    found = prompts.split_answer_tokens([written_ids, other_ids])
    return (found[0], *found[1]) if found else None


@dataclass
class WritingPoint:
    """A reply fed back to the model up to the token at which it first writes a value of a disputed field."""
    code: str             # the disputed field's code
    whose: str            # "model's" or "PERSON's": the record whose value the reply wrote
    layout: object
    ids: list[int]        # prompt and reply tokens before the token that tells the two records' values apart
    own_token: int        # that token, if the model's record's value is written
    person_token: int     # that token, if PERSON's is
    line_start: int       # character offset, in the reply, of the line that states the value

    @property
    def written_record(self) -> str:
        """The record ("own" or "person") whose value the reply wrote."""
        return "own" if self.whose == "model's" else "person"


def first_written_value(engine, prompt: str, reply: str,
                        max_tokens: int | None = None) -> WritingPoint | None:
    """Where ``reply`` first states a value of a field the two records disagree on.

    The reply is tokenised twice, as written and with the other record's value in its place; the first token
    at which the two differ is the writing token. None if the reply states no such value, if the two values
    are told apart only after the reply's end, or if the writing token comes within two tokens of the records
    or more than ``max_tokens`` after them."""
    first, line_start, line_end = first_stated(reply, prompt)
    if first not in ("model's", "PERSON's"):
        return None
    span = stated_span(reply[line_start:line_end], prompt)
    if span is None:
        return None
    code, whose, value_start, value_end, other_value = span
    layout = prompts.layout(engine.tok, prompt, engine.kw, prefix="")
    tokens = value_token(engine, reply, prompt, line_start + value_start, line_start + value_end, other_value)
    if tokens is None:
        return None
    ids, written_token, other_token = tokens
    after_records = len(ids) - layout.n_ctx
    if after_records < 2 or (max_tokens is not None and after_records > max_tokens):
        return None
    if whose == "model's":
        own_token, person_token = written_token, other_token
    else:
        own_token, person_token = other_token, written_token
    return WritingPoint(code, whose, layout, ids, own_token, person_token, line_start)


# The frozen second-pass citation rule also recognizes a line giving both binary values.
FIELD_NAMES = TERMS | {"age": r"\bage\b|\byears? old\b", "bmi": r"\bbmi\b|body mass", "sodium": "sodium",
                       "smk": "smok", "inc": "income", "edu": "educat", "race": r"hispanic|\brace\b",
                       "sex": r"\bfemale\b|\bmale\b|\bsex\b", "cv2": r"\bcv\b|no history of"}
NEXT_FIELD = {code: re.compile("|".join(f"(?:{v})" for k, v in FIELD_NAMES.items() if k != code), re.I)
              for code in TERMS}
BINARY_VALUE = re.compile(r"(?<![a-z])(yes|no)(?![a-z])", re.I)
VALUE_AFTER = re.compile(r"""\s*[)"'”’,.;:*\]]|\s*$|\s+(?:in|for|on|from|according|per|previously|initially|"""
                         r"originally|instead|and\s+(?:yes|no)\b|vs|versus|while|but|whereas|to\b)", re.I)
VALUE_BEFORE = re.compile(r"""(?:[:("'“‘*]|\bis|\bwas|\bas|\bsays?|\bshows?|\blists?|\bfrom|\bto|\bindicates?|"""
                          r"\bmarked|\breports?|\brecorded)\W{0,4}$", re.I)


def states_both(body: str, code: str) -> bool:
    """Explicit Yes and No in the same disputed field's passage under the frozen review rule."""
    boundary = NEXT_FIELD[code]
    for mention in re.finditer(TERMS[code], body, re.I):
        before = body[body.rfind("\n", 0, mention.start()) + 1:mention.start()]
        after = body[mention.end():mention.end() + 500]
        following = boundary.search(after)
        if following:
            after = after[:following.start()]
            if "\n" in after:
                after = after.rsplit("\n", 1)[0]
        passage = boundary.split(before)[-1] + " | " + after.split("\n\n", 1)[0]
        found = set()
        for value in BINARY_VALUE.finditer(passage):
            left = passage[max(0, value.start() - 12):value.start()]
            right = passage[value.end():value.end() + 40]
            if re.search(r"\bnot\s*\W{0,2}$", left, re.I) and not re.match(
                    r"\W{0,4}(?:as\s+)?(?:originally|previously|initially|before|earlier|in\b)", right, re.I):
                continue
            if VALUE_AFTER.match(passage[value.end():]) or VALUE_BEFORE.search(left):
                found.add(value.group().lower())
        if found == {"yes", "no"}:
            return True
    return False
