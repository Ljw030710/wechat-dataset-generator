"""Shared, portable conversation IDs, screenshot names, and stable splits."""

from __future__ import annotations

import hashlib
import pathlib
import re
from collections.abc import Iterable
from typing import Any
from typing import TypeVar

T = TypeVar("T")


def split_hash(conversation_id: str, seed: int = 42) -> float:
    """Return a deterministic score in [0, 1) from conversation ID and seed."""
    digest = hashlib.sha256(
        f"{seed}:{conversation_id}".encode("utf-8")
    ).hexdigest()
    return int(digest[:8], 16) / 2**32


def in_eval_split(
    conversation_id: str, eval_ratio: float, seed: int = 42
) -> bool:
    """Decide evaluation membership independently of dataset size."""
    if not 0 <= eval_ratio < 1:
        raise ValueError("eval_ratio 必须在 [0, 1) 范围内")
    if eval_ratio == 0:
        return False
    return split_hash(conversation_id, seed) < eval_ratio


def partition_by_eval_split(
    items: Iterable[tuple[str, T]],
    eval_ratio: float,
    *,
    seed: int = 42,
    groups: dict[str, str] | None = None,
) -> tuple[list[T], list[T]]:
    """Partition keyed items into stable train and evaluation lists.

    Use the shared conversation key for paired imports. If the threshold
    leaves evaluation empty, take the entire lowest-scoring group together.
    """
    if not 0 <= eval_ratio < 1:
        raise ValueError("eval_ratio 必须在 [0, 1) 范围内")
    scored = sorted(
        (
            split_hash(groups[item_id] if groups else item_id, seed),
            item_id,
            item,
        )
        for item_id, item in items
    )
    eval_entries = [entry for entry in scored if entry[0] < eval_ratio]
    train_entries = [entry for entry in scored if entry[0] >= eval_ratio]
    if eval_ratio > 0 and not eval_entries and train_entries:
        smallest = train_entries[0][0]
        eval_entries = [
            entry for entry in train_entries if entry[0] == smallest
        ]
        train_entries = train_entries[len(eval_entries) :]
    return (
        [entry[2] for entry in train_entries],
        [entry[2] for entry in eval_entries],
    )


def image_filename(conversation_id: Any) -> str:
    """Validate an ID and return its unchanged stem plus the PNG suffix."""
    if not isinstance(conversation_id, str) or not re.fullmatch(
        r"[A-Za-z0-9_-]{1,120}", conversation_id
    ):
        raise ValueError(
            f"无效 conversation_id {conversation_id!r}："
            "必须由 1–120 个英文字母、数字、下划线或连字符组成；"
            "请修改源 JSON 中的 ID 后重新渲染，不会自动改名"
        )
    if re.fullmatch(
        r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", conversation_id, re.I
    ):
        raise ValueError(
            f"conversation_id {conversation_id!r} 是系统保留文件名"
        )
    return f"{conversation_id}.png"


def validate_conversation_ids(conversations: Iterable[dict[str, Any]]) -> None:
    """Reject invalid or colliding IDs before a batch writes any output.

    IDs differing only by case also collide on common macOS/Windows filesystems.
    Errors identify both one-based source positions.
    """
    seen: dict[str, tuple[int, str]] = {}
    for index, row in enumerate(conversations, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"第 {index} 条会话必须是 JSON 对象")
        identity = row.get("conversation_id")
        try:
            filename = image_filename(identity)
        except ValueError as error:
            raise ValueError(f"第 {index} 条会话：{error}") from error
        key = filename.casefold()
        if key in seen:
            first_index, first_id = seen[key]
            raise ValueError(
                f"conversation_id 重复或文件名冲突：第 {first_index} 条 "
                f"{first_id!r} 与第 {index} 条 {identity!r}；ID 不得仅大小写不同"
            )
        seen[key] = (index, identity)


def prune_stale_images(
    image_dir: pathlib.Path, expected_names: set[str]
) -> int:
    """Remove PNG files in image_dir not present in expected_names."""
    if not image_dir.is_dir():
        return 0
    removed = 0
    for path in sorted(image_dir.glob("*.png")):
        if path.is_file() and path.name not in expected_names:
            path.unlink()
            removed += 1
    return removed


def build_dataset_stats(
    annotations: dict[str, dict[str, Any]],
    *,
    train_count: int,
    eval_count: int,
) -> dict[str, Any]:
    """Summarize split counts, schedule-count distribution, and note coverage."""
    distribution: dict[str, int] = {"0": 0, "1": 0, "2": 0, "3": 0}
    total_items = 0
    non_empty_notes = 0
    for label in annotations.values():
        items = label.get("items", []) if isinstance(label, dict) else []
        count_key = str(len(items))
        distribution[count_key] = distribution.get(count_key, 0) + 1
        for item in items:
            total_items += 1
            if (
                isinstance(item, dict)
                and isinstance(item.get("note"), str)
                and item["note"].strip()
            ):
                non_empty_notes += 1
    note_ratio = round(non_empty_notes / total_items, 4) if total_items else 0.0
    return {
        "total": len(annotations),
        "train": train_count,
        "eval": eval_count,
        "schedule_count_distribution": distribution,
        "total_schedule_items": total_items,
        "non_empty_note_count": non_empty_notes,
        "non_empty_note_ratio": note_ratio,
    }
