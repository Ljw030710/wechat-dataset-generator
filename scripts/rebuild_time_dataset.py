#!/usr/bin/env python3
"""Offline re-render of an existing image dataset with its original train/eval IDs."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import dataset_generation
import export_group_llamafactory_dataset as group
import export_llamafactory_dataset as private
import organize_all_datasets as organize
import time_anchors
import wechat_screenshot as renderer
from conversation_identity import image_filename
from conversation_identity import validate_conversation_ids
from export_llamafactory_dataset import atomic_json_write


def render(job: tuple[dict, Path, Path]) -> None:
    """Render a complete conversation without changing the source corpus."""
    row, images, font = job
    unit = renderer.normalize_conversation(row, 0)
    name = row["conversation_id"]
    try:
        renderer.render_conversation(
            unit,
            images / image_filename(name),
            width=900,
            font_path=font,
            self_name=renderer.choose_self(unit, None),
            fixed_height=round(900 * renderer.IOS_SCREEN_RATIO),
            avatar_sheet=renderer.DEFAULT_AVATAR_SHEET,
        )
    except (OSError, ValueError) as error:
        raise ValueError(f"{name}: {error}") from error


def read_splits(base: Path) -> dict[str, str]:
    """Reuse membership only, never parse old assistant answers as new labels."""
    splits = {}
    for part in ("train", "eval"):
        path = base / f"{organize.DATASET_NAME}_{part}.json"
        for item in organize.load_json(path):
            cid = organize.record_id(item, path)
            if cid in splits:
                raise ValueError(f"重复的原始样本：{cid}")
            splits[cid] = part
    return splits


def write_pairs(
    out: Path, rows: list[dict], splits: dict[str, str]
) -> dict[str, int]:
    """Derive within-split counterfactual pairs with identical screenshot bytes.

    Use one future appointment per chat. No other dates are fabricated.
    This optional diagnostic is separate from the default SFT registry.
    """
    pairs = {"train": [], "eval": []}
    for row in rows:
        key = row["conversation_id"]
        ctx = time_anchors.context_for(row)
        at_capture = time_anchors.stamp(
            row, imported_at=ctx.captured_at.isoformat()
        )
        candidates = time_anchors.project(at_capture)["items"]
        if (
            len(candidates) != 1
            or not candidates[0]["time"]
            or not ctx.reliable
        ):
            continue
        event = candidates[0]
        due = dt.datetime.fromisoformat(
            event["date"] + "T" + event["time"]
        ).replace(tzinfo=ctx.imported_at.tzinfo)
        due = due.astimezone(dt.UTC)
        available = int(
            (due - ctx.captured_at.astimezone(dt.UTC)).total_seconds() // 60
        )
        if available < 1:
            continue
        rnd = bytes.fromhex(time_anchors.group_id(row))
        before = due - dt.timedelta(minutes=min(available, 1 + rnd[0]))
        after = due + dt.timedelta(minutes=1 + rnd[1])
        builder = group if "group_name" in row else private
        for when, active in [(before, True), (after, False)]:
            sample = time_anchors.stamp(row, imported_at=when.isoformat())
            target = time_anchors.project(sample)
            if bool(target["items"]) != active:
                raise ValueError(f"{key} 导入前后标签不一致")
            record = builder.build_sft_record(
                f"images/{key}.png", target, conversation=sample
            )
            pairs[splits[key]].append(json.dumps(record, ensure_ascii=False))
    for split, lines in pairs.items():
        (out / f"clock_pairs_{split}.jsonl").write_text(
            "".join(line + "\n" for line in lines), encoding="utf-8"
        )
    return {split: len(lines) // 2 for split, lines in pairs.items()}


def main(argv: list[str] | None = None) -> None:
    """Rebuild to a new directory; skip IDs in the supplied review JSONL."""
    parser = argparse.ArgumentParser(
        description="按原训练/验证分区离线重渲染双时间样本"
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--original", type=Path, default=Path("llamafactory_merged")
    )
    parser.add_argument(
        "--review", type=Path, required=True, help="待复核 JSONL，每行含 id"
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--font")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers 至少为 1")
    if args.output.exists():
        parser.error("输出目录已存在，请指定新目录以保留已有数据")
    splits = read_splits(args.original)
    excluded = {
        json.loads(line)["id"]
        for line in args.review.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if excluded - splits.keys():
        parser.error("复核清单不属于原始分区")
    for key in excluded:
        del splits[key]
    by_kind = {}
    for kind in ("private", "group"):
        rows = []
        for source in organize.load_json(args.data / f"{kind}_dataset.json"):
            if source["conversation_id"] in splits:
                dataset_generation.validate_conversation(source, kind)
                rows.append(time_anchors.stamp(source, "mixed", seed=args.seed))
        by_kind[kind] = rows
    all_rows = by_kind["private"] + by_kind["group"]
    validate_conversation_ids(all_rows)
    if len(all_rows) != len(splits) or not all_rows:
        parser.error("分区中有缺失原对话的样本，请先复核")
    font = renderer.resolve_font(args.font)
    out = args.output
    out.mkdir(parents=True)
    images = out / "images"
    images.mkdir()
    for kind, rows in by_kind.items():
        atomic_json_write(out / f"{kind}_conversations.json", rows)
    atomic_json_write(
        out / "source_split.json",
        {"seed": args.seed, "excluded_ids": sorted(excluded), "splits": splits},
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = ((row, images, font) for row in all_rows)
        for index, _ in enumerate(pool.map(render, jobs, chunksize=4), 1):
            if index % 100 == 0 or index == len(all_rows):
                print(f"已渲染 {index}/{len(all_rows)}", flush=True)
    train, valid, total = organize.build_dataset(
        by_kind["private"],
        by_kind["group"],
        {},
        {},
        out,
        seed=args.seed,
        eval_ratio=0,
        original_splits=splits,
    )
    organize.validate_output(out, len(all_rows))
    print("同图前后对照组数", write_pairs(out, all_rows, splits))
    print(f"合计 {total}，训练 {train}，验证 {valid}，隔离 {len(excluded)}")


if __name__ == "__main__":
    main()
