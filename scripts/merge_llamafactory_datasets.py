#!/usr/bin/env python3
"""Merge private and group multimodal exports for LLaMA-Factory."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
from typing import Any

import time_anchors
from conversation_identity import build_dataset_stats
from conversation_identity import prune_stale_images
from conversation_identity import split_hash

DEFAULT_DATASET_NAME = "wechat_all_green_schedule"


def atomic_json_write(path: pathlib.Path, value: Any) -> None:
    """Write UTF-8 JSON via a sibling temporary file, replacing the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def load_records(path: pathlib.Path) -> list[dict[str, Any]]:
    """Validate SFT records with one relative image reference per record."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"{path} 顶层必须是 JSON 数组")
    records: list[dict[str, Any]] = []
    for index, record in enumerate(value):
        if not isinstance(record, dict) or tuple(record.keys()) != (
            "messages",
            "images",
        ):
            raise ValueError(f"{path}[{index}] 字段必须为 messages, images")
        messages = record["messages"]
        images = record["images"]
        if (
            not isinstance(messages, list)
            or not isinstance(images, list)
            or len(images) != 1
        ):
            raise ValueError(f"{path}[{index}] 必须包含消息和恰好一张图片")
        image_tokens = sum(
            message.get("content", "").count("<image>")
            for message in messages
            if isinstance(message, dict)
            and isinstance(message.get("content"), str)
        )
        if image_tokens != len(images):
            raise ValueError(f"{path}[{index}] 的 <image> 数量与 images 不一致")
        image_ref = images[0]
        if (
            not isinstance(image_ref, str)
            or pathlib.Path(image_ref).is_absolute()
        ):
            raise ValueError(f"{path}[{index}] 图片必须使用相对路径")
        records.append(record)
    return records


def dataset_info_entry(file_name: str) -> dict[str, Any]:
    """Return the ShareGPT column mapping for a LLaMA-Factory data file."""
    return {
        "file_name": file_name,
        "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
        },
    }


def load_time_context(
    directory: pathlib.Path,
    identities: set[str],
) -> dict[str, dict[str, Any]]:
    """Read available anchor metadata without inventing dates for legacy rows."""
    path = directory / "time_context.json"
    if not path.is_file():
        return {}
    contexts = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(contexts, dict) or not contexts.keys() <= identities:
        raise ValueError(f"{path} 时间锚点与标注 ID 不一致")
    for identity, context in contexts.items():
        if not isinstance(context, dict) or not isinstance(
            context.get("group_id"), str
        ):
            raise ValueError(f"{path} 样本 {identity} 缺少有效分组")
    return contexts


def load_past_due(
    directory: pathlib.Path,
    identities: set[str],
) -> dict[str, list[dict[str, Any]]]:
    """Read elapsed commitments separately from trainable SFT answers."""
    path = directory / "past_due_review.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.keys() <= identities:
        raise ValueError(f"{path} 过期待复核数据与标注 ID 不一致")
    return {
        key: time_anchors.validate_target({"items": items})["items"]
        for key, items in data.items()
    }


def merge_exports(
    private_dir: pathlib.Path,
    group_dir: pathlib.Path,
    output_dir: pathlib.Path,
    *,
    dataset_name: str = DEFAULT_DATASET_NAME,
    seed: int = 42,
) -> tuple[int, int, int]:
    """Merge exports without changing training and evaluation membership.

    Args:
        private_dir: Private-chat export with split files and annotations.
        group_dir: Group-chat export with split files and annotations.
        output_dir: Destination for merged JSON files and copied images.
        dataset_name: Prefix for split files and dataset registry entries.
        seed: Seed used to shuffle rows within each existing split.

    Returns:
        A tuple of training row count, evaluation row count, and image count.

    Raises:
        ValueError: Records are malformed, annotation IDs overlap, or image
            names refer to different contents.
        FileNotFoundError: A referenced source image is missing.
    """
    sources = (
        (
            private_dir,
            private_dir / "wechat_private_green_schedule_train.json",
            private_dir / "wechat_private_green_schedule_eval.json",
        ),
        (
            group_dir,
            group_dir / "wechat_group_green_schedule_train.json",
            group_dir / "wechat_group_green_schedule_eval.json",
        ),
    )
    train_with_sources: list[tuple[pathlib.Path, dict[str, Any]]] = []
    eval_with_sources: list[tuple[pathlib.Path, dict[str, Any]]] = []
    annotations: dict[str, Any] = {}
    contexts: dict[str, dict[str, Any]] = {}
    past_due = {}

    for source_dir, train_path, eval_path in sources:
        train = load_records(train_path)
        evaluation = load_records(eval_path)
        train_with_sources.extend((source_dir, row) for row in train)
        eval_with_sources.extend((source_dir, row) for row in evaluation)

        # The same directory can retain old schedule and teacher annotations.
        # Only a complete match to the current splits is safe to merge.
        source_annotations = {}
        for row in train + evaluation:
            identity = pathlib.Path(row["images"][0]).stem
            if identity in source_annotations:
                raise ValueError(f"标注 ID 重复：{identity}")
            try:
                answer = row["messages"][-1]
                if answer["role"] != "assistant":
                    raise ValueError("缺少 assistant 标签")
                source_annotations[identity] = time_anchors.validate_target(
                    json.loads(answer["content"])
                )
            except (IndexError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"无效训练答案：{identity}") from error
        if not any(
            json.loads(path.read_text(encoding="utf-8")) == source_annotations
            for path in sorted(source_dir.glob("annotations*.json"))
        ):
            raise ValueError(f"{source_dir} 当前训练答案与标注不一致")
        duplicate_ids = set(annotations) & set(source_annotations)
        if duplicate_ids:
            raise ValueError(f"标注 ID 重复：{sorted(duplicate_ids)[:3]}")
        annotations.update(source_annotations)
        contexts.update(load_time_context(source_dir, set(source_annotations)))
        past_due.update(load_past_due(source_dir, set(source_annotations)))

    # A merge must not turn two import times of one screenshot into a train/test leak.
    def groups_in(split: list[tuple[pathlib.Path, dict[str, Any]]]) -> set[str]:
        identities = (pathlib.Path(row["images"][0]).stem for _, row in split)
        return {
            contexts.get(key, {}).get("group_id", key) for key in identities
        }

    if groups_in(train_with_sources) & groups_in(eval_with_sources):
        raise ValueError(
            "同一会话的不同导入时间分散在训练集与验证集，请按会话重新划分"
        )

    def order_key(
        item: tuple[pathlib.Path, dict[str, Any]],
    ) -> tuple[float, str]:
        stem = pathlib.Path(item[1]["images"][0]).stem
        return split_hash(stem, seed), stem

    train_with_sources.sort(key=order_key)
    eval_with_sources.sort(key=order_key)
    all_rows = train_with_sources + eval_with_sources
    image_output = output_dir / "images"
    image_output.mkdir(parents=True, exist_ok=True)
    copied_names: set[str] = set()
    for source_dir, record in all_rows:
        image_ref = record["images"][0]
        source_image = source_dir / image_ref
        if not source_image.is_file():
            raise FileNotFoundError(f"缺少图片：{source_image}")
        image_name = pathlib.Path(image_ref).name
        destination = image_output / image_name
        if image_name in copied_names:
            if (
                not destination.is_file()
                or source_image.read_bytes() != destination.read_bytes()
            ):
                raise ValueError(f"图片文件名冲突：{image_name}")
            continue
        shutil.copy2(source_image, destination)
        copied_names.add(image_name)

    source_image_dirs = {
        (private_dir / "images").resolve(),
        (group_dir / "images").resolve(),
    }
    if image_output.resolve() not in source_image_dirs:
        removed = prune_stale_images(image_output, copied_names)
        if removed:
            print(f"已清理 {removed} 张过期图片")

    train_file = f"{dataset_name}_train.json"
    eval_file = f"{dataset_name}_eval.json"
    atomic_json_write(
        output_dir / train_file, [row for _, row in train_with_sources]
    )
    atomic_json_write(
        output_dir / eval_file, [row for _, row in eval_with_sources]
    )
    atomic_json_write(output_dir / "annotations_schedule.json", annotations)
    atomic_json_write(output_dir / "time_context.json", contexts)
    atomic_json_write(output_dir / "past_due_review.json", past_due)
    atomic_json_write(
        output_dir / "dataset_info.json",
        {
            f"{dataset_name}_train": dataset_info_entry(train_file),
            f"{dataset_name}_eval": dataset_info_entry(eval_file),
        },
    )
    atomic_json_write(
        output_dir / "stats.json",
        build_dataset_stats(
            annotations,
            train_count=len(train_with_sources),
            eval_count=len(eval_with_sources),
        ),
    )
    return len(train_with_sources), len(eval_with_sources), len(copied_names)


def main() -> int:
    """Run the command-line interface and return its exit status."""
    parser = argparse.ArgumentParser(
        description="合并私聊和群聊的 LLaMA-Factory 多模态数据"
    )
    parser.add_argument(
        "--private",
        type=pathlib.Path,
        default=pathlib.Path("llamafactory_data"),
    )
    parser.add_argument(
        "--group",
        type=pathlib.Path,
        default=pathlib.Path("llamafactory_group_data"),
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("llamafactory_combined_data"),
    )
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        train_count, eval_count, image_count = merge_exports(
            args.private,
            args.group,
            args.output,
            dataset_name=args.dataset_name,
            seed=args.seed,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(
        f"完成：训练集 {train_count} 条，验证集 {eval_count} 条，"
        f"图片 {image_count} 张 -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
