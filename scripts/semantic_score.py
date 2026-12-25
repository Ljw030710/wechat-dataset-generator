"""Score BubbleTodo predictions, separating hard errors and unresolved meaning."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from time_anchors import validate_target


def unique(obj):
    """Fail closed on duplicate JSON keys."""
    data = dict(obj)
    if len(data) != len(obj):
        raise ValueError("duplicate JSON key")
    return data


def parse(raw):
    """Decode the raw response rather than trusting a model's parsed metadata."""
    try:
        return validate_target(json.loads(raw, object_pairs_hook=unique))
    except (ValueError, TypeError, OverflowError):
        return None


def by_id(path):
    """Reject duplicate identifiers, including identical duplicate predictions."""
    result = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line, object_pairs_hook=unique)
        if not isinstance(row["id"], str) or row["id"] in result:
            raise ValueError("Repeated or missing id")
        result[row["id"]] = row
    return result


def slot(item):
    """A time-only match is diagnostic and never certifies meaning."""
    return (item["date"], item["time"])


def score_row(ref, prediction):
    """Match each item at most once, count duplicate, missing and extra items."""
    gold = validate_target(ref["target"])
    if ref["id"] != prediction["id"] or (
        "gold" in prediction and prediction["gold"] != gold
    ):
        raise ValueError("Wrong evaluation reference")
    parsed = parse(prediction["text"])
    expected = gold["items"]
    items = [] if parsed is None else parsed["items"]
    if len(ref["checks"]) != len(expected):
        raise ValueError("Reference count mismatch")
    # Dates are exact to the minute. A verified title and note must be attached
    # to that very same item. An unseen wording stays pending.
    choices = []
    for x, check in zip(expected, ref["checks"], strict=True):
        titles = {x["title"], *check["accepted_titles"]}
        choices.append(
            [
                i
                for i, y in enumerate(items)
                if slot(y) == slot(x)
                and y["note"] == x["note"]
                and y["title"] in titles
            ]
        )
    matched = {}

    def assign(j, seen):
        for i in choices[j]:
            if i in seen:
                continue
            seen.add(i)
            if i not in matched or assign(matched[i], seen):
                matched[i] = j
                return True
        return False

    for j in range(len(expected)):
        assign(j, set())
    dates = sum(
        (
            Counter(x["date"] for x in expected)
            & Counter(x["date"] for x in items)
        ).values()
    )
    slots = sum(
        (Counter(map(slot, expected)) & Counter(map(slot, items))).values()
    )
    strict_ok = parsed is not None and len(expected) == len(items) == len(
        matched
    )
    block_hits = []
    for blocked in ref["blocked"]:
        if any(
            y["title"] == blocked["title"]
            and (
                blocked["reason"] != "superseded"
                or y["time"] == blocked["time"]
            )
            for y in items
        ):
            block_hits.append(blocked["reason"])
    return dict(
        id=ref["id"],
        scenario=ref["scenario"],
        valid=parsed is not None,
        exact=parsed == gold,
        expected=len(expected),
        predicted=len(items),
        dates=dates,
        slots=slots,
        known_matches=len(matched),
        all_known=strict_ok,
        blocked_title_hits=block_hits,
        needs_review=bool(
            items and expected and len(matched) < min(len(items), len(expected))
        ),
        hard_pass=parsed is not None and slots == len(expected) == len(items),
    )


def summarize(rows):
    """Expose denominators; invalid empty responses are not counted as correct."""
    pos = [r for r in rows if r["expected"]]
    neg = [r for r in rows if not r["expected"]]
    return dict(
        rows=len(rows),
        invalid=sum(not r["valid"] for r in rows),
        exact=sum(r["exact"] for r in rows),
        positives=len(pos),
        empty=len(neg),
        empty_false_create=sum(bool(r["predicted"]) for r in neg),
        empty_correct=sum(r["valid"] and not r["predicted"] for r in neg),
        positive_returned=sum(bool(r["predicted"]) for r in pos),
        missed_rows=sum(not r["predicted"] for r in pos),
        positive_count_correct=sum(
            r["expected"] == r["predicted"] for r in pos
        ),
        positive_all_slots_correct=sum(r["hard_pass"] for r in pos),
        expected_items=sum(r["expected"] for r in rows),
        returned_items=sum(r["predicted"] for r in rows),
        date_matches=sum(r["dates"] for r in rows),
        slot_matches=sum(r["slots"] for r in rows),
        known_matches=sum(r["known_matches"] for r in rows),
        positive_all_known=sum(r["all_known"] for r in pos),
        needs_review=sum(r["needs_review"] for r in rows),
        blocked_title_hits=dict(
            Counter(v for r in rows for v in r["blocked_title_hits"])
        ),
    )


def report(refs, preds):
    """Report positives, negative strata and within-image clock changes separately."""
    if refs.keys() != preds.keys():
        raise ValueError("Predictions and reference IDs differ")
    rows = {k: score_row(r, preds[k]) for k, r in refs.items()}
    summary = {}
    for part in ("main", "challenge"):
        sub = [r for k, r in rows.items() if k.startswith(part + "-")]
        if not sub:
            continue
        summary[part] = summarize(sub)
        summary[part + "_strata"] = {
            s: summarize([r for r in sub if r["scenario"] == s])
            for s in sorted({x["scenario"] for x in sub})
        }
    pairs = [k[:-1] for k in rows if k.startswith("pair-") and k.endswith("-0")]
    if pairs:
        if 2 * len(pairs) != sum(k.startswith("pair-") for k in rows):
            raise ValueError("Missing clock pair")
        for prefix in pairs:
            early, late = refs[prefix + "0"], refs[prefix + "1"]
            if (
                early["conversation_id"] != late["conversation_id"]
                or not early["target"]["items"]
                or late["target"]["items"]
            ):
                raise ValueError("Mismatched clock pair")
        a = [rows[k + "0"] for k in pairs]
        b = [rows[k + "1"] for k in pairs]
        summary["clock_pairs"] = dict(
            pairs=len(a),
            early_returned=sum(bool(r["predicted"]) for r in a),
            late_false_create=sum(bool(r["predicted"]) for r in b),
            late_invalid=sum(not r["valid"] for r in b),
            switched=sum(
                bool(x["predicted"]) and y["hard_pass"]
                for x, y in zip(a, b, strict=True)
            ),
            both_hard_pass=sum(
                x["hard_pass"] and y["hard_pass"]
                for x, y in zip(a, b, strict=True)
            ),
        )
    if not summary:
        raise ValueError("No supported cases")
    return summary, rows


def adjudicate(ref, prediction, response):
    """Keep Flash advisory. Hard errors cannot be promoted by a judge."""
    row = score_row(ref, prediction)
    if not row["valid"]:
        return "invalid"
    if row["expected"] != row["predicted"]:
        return "count_error"
    if not row["hard_pass"]:
        return "time_error"
    if row["blocked_title_hits"]:
        return "blocked"
    if not row["expected"]:
        return "correct_empty"
    if not response or response.get("status") != "verified":
        return "known_title" if row["all_known"] else "needs_review"
    answer = response["answer"]
    if answer["verdict"] == "label_issue":
        return "check_reference"
    if answer["verdict"] != "pass":
        return "needs_review"
    target = ref["target"]["items"]
    outputs = parse(prediction["text"])["items"]
    if sorted(x for x, _ in answer["matches"]) != list(
        range(len(target))
    ) or sorted(y for _, y in answer["matches"]) != list(range(len(outputs))):
        return "needs_review"
    if any(slot(target[i]) != slot(outputs[j]) for i, j in answer["matches"]):
        return "time_conflict"
    # A quote may be correct while the candidate contradicts it. A previously
    # unseen paraphrase needs a second look even when Flash says "pass".
    return "known_title" if row["all_known"] else "needs_review"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("refs", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    summary, rows = report(by_id(args.refs), by_id(args.predictions))
    args.out.write_text(
        json.dumps(
            dict(summary=summary, rows=rows), ensure_ascii=False, indent=2
        )
        + "\n"
    )
    print({k: v for k, v in summary.items() if not k.endswith("strata")})
