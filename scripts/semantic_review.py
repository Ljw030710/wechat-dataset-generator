"""Prepare text-only jobs and join reviewed results without making API calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import flash_judge as judge
import semantic_score as score
from semantic_pack import dump_lines


def prepare(refs, preds, tag, selected):
    """Bind each reviewed input to the original sample and its candidate."""
    if not tag or len(selected) != len(set(selected)):
        raise ValueError("Unique model label and sample IDs required")
    jobs = []
    for key in selected:
        ref = refs[key]
        pred = preds[key]
        score.score_row(ref, pred)
        candidate = score.parse(pred["text"])
        if candidate is not None:
            jobs.append(
                dict(id=f"{tag}/{key}", data=judge.payload(ref, candidate))
            )
    return jobs


def join(refs, preds, tag, selected, ledger):
    """Keep decisions and the judge's assessment separate. Reject stale caches."""
    jobs = {j["id"]: j for j in prepare(refs, preds, tag, selected)}
    expected = {
        k: hashlib.sha256(
            (judge.MODEL + judge.PROMPT + judge.compact(j["data"])).encode()
        ).hexdigest()
        for k, j in jobs.items()
    }
    reservations = set()
    records = {}
    for row in ledger:
        key = row["id"]
        if key not in jobs:
            continue
        if row["status"] == "reserved":
            if key in reservations or row["input_digest"] != expected[key]:
                raise ValueError("Duplicate or stale reservation")
            reservations.add(key)
            continue
        if key not in reservations or key in records:
            raise ValueError("Orphaned or duplicate judge response")
        if row["status"] == "verified":
            judge.verify(jobs[key]["data"], row["answer"])
        records[key] = row
    for key in selected:
        full_id = f"{tag}/{key}"
        result = records.get(full_id)
        decision = score.adjudicate(refs[key], preds[key], result)
        yield dict(
            id=key,
            decision=decision,
            judge_status=(result or {}).get("status", "not_evaluated"),
            judge=(result or {}).get("answer"),
        )


def main():
    """Export a reviewed subset or integrate its ledger into offline diagnostics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "join"))
    parser.add_argument("references", nargs="+", type=Path)
    parser.add_argument("--predictions", nargs="+", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def load(paths):
        merged = {}
        for p in paths:
            rows = score.by_id(p)
            if rows.keys() & merged.keys():
                raise ValueError("Duplicate sample")
            merged.update(rows)
        return merged

    params = (
        load(args.references),
        load(args.predictions),
        args.tag,
        json.loads(args.ids.read_text()),
    )
    if args.action == "prepare":
        rows = prepare(*params)
    else:
        if not args.ledger:
            parser.error("join requires --ledger")
        rows = list(
            join(*params, map(json.loads, args.ledger.read_text().splitlines()))
        )
    if args.out.exists():
        parser.error("Choose a new output file")
    dump_lines(args.out, rows)


if __name__ == "__main__":
    main()
