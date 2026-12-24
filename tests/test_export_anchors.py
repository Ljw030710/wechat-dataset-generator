from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import export_group_llamafactory_dataset as group
import export_llamafactory_dataset as private
import merge_llamafactory_datasets as merge
import organize_all_datasets as organize
import time_anchors

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def sample(kind):
    row = json.loads((EXAMPLES / f"{kind}_demo.json").read_text())[0]
    row.update(
        captured_at="2026-09-20T10:10:00+08:00",
        imported_at="2026-09-21T14:59:00+08:00",
        timezone="Asia/Shanghai",
    )
    return row


def image_for(row, images):
    images.mkdir(exist_ok=True, parents=True)
    info = PngInfo()
    info.add_text("bubbletodo_render_id", time_anchors.render_id(row))
    image = images / f"{row['conversation_id']}.png"
    Image.new("RGB", (10, 10)).save(image, pnginfo=info)
    return image


@pytest.mark.parametrize(
    ("kind", "exporter"), [("private", private), ("group", group)]
)
def test_time_filter_and_split_by_conversation(tmp_path, kind, exporter):
    first = sample(kind)
    second = dict(
        first, conversation_id="later", imported_at="2026-09-21T15:01:00+08:00"
    )
    source, images, output = (
        tmp_path / "raw.json",
        tmp_path / "images",
        tmp_path / "export",
    )
    source.write_text(json.dumps([first, second]))
    original = image_for(first, images)
    (images / "later.png").write_bytes(original.read_bytes())
    assert exporter.export_dataset(source, images, output, eval_ratio=0.5) == (
        0,
        2,
    )
    contexts = json.loads((output / "time_context.json").read_text())
    answers = json.loads((output / "annotations_schedule.json").read_text())
    early = first["conversation_id"]
    assert contexts[early]["group_id"] == contexts["later"]["group_id"]
    assert contexts[early]["imported_at"] != contexts["later"]["imported_at"]
    assert contexts[early]["conversation_anchor_datetime"].startswith(
        "2026-09-20"
    )
    assert answers[early]["items"][0]["date"] == "2026-09-21"
    assert answers["later"] == {"items": []}
    assert json.loads((output / "past_due_review.json").read_text()) == {
        "later": answers[early]["items"]
    }
    records = json.loads(next(output.glob("*_eval.json")).read_text())
    for record in records:
        key = Path(record["images"][0]).stem
        user, assistant = record["messages"]
        prompt = user["content"]
        assert prompt.count("<image>") == 1
        assert "2026-09-20" in prompt and "2026-09-21" in prompt
        assert contexts[key]["imported_at"][11:16] in prompt
        assert "15:00" not in prompt and "group_id" not in prompt
        assert organize._is_valid_user_prompt(prompt)
        assert json.loads(assistant["content"]) == answers[key]


@pytest.mark.parametrize(
    ("kind", "exporter"), [("private", private), ("group", group)]
)
def test_teacher_cache_depends_on_import_and_filters_expiry(
    tmp_path, kind, exporter
):
    row = sample(kind)
    source, images, output = (
        tmp_path / "raw.json",
        tmp_path / "images",
        tmp_path / "export",
    )
    image_for(row, images)
    candidate = exporter.label_from_schedule(row)
    client = Mock(
        provider_name="offline", api_url="https://example.invalid", model="stub"
    )
    client.complete.side_effect = lambda *a, **kw: copy.deepcopy(candidate)

    def run():
        source.write_text(json.dumps([row]))
        exporter.export_dataset(
            source,
            images,
            output,
            eval_ratio=0,
            label_mode="teacher",
            client=client,
            delay=0,
        )
        return json.loads((output / "annotations_teacher.json").read_text())[
            row["conversation_id"]
        ]

    assert run() == candidate and run() == candidate
    assert client.complete.call_count == 1
    payload = exporter.annotation_payload(row)
    assert payload["imported_at"] == row["imported_at"]
    assert "schedule" not in payload
    row["imported_at"] = "2026-09-21T16:00:00+08:00"
    assert run() == {"items": []}
    assert client.complete.call_count == 2
    row["captured_at"] = "2026-09-20T10:55:00+08:00"
    with pytest.raises(ValueError):
        run()
    assert client.complete.call_count == 2


def test_teacher_does_not_leak_missing_chat_date():
    row = sample("private")
    row.update(anchor_reliable=False, conversation_id="conv_20260920_101000")
    payload = private.annotation_payload(row)
    assert payload["conversation_anchor_datetime"] is None
    assert payload["captured_at"] is None
    assert "conversation_id" not in payload
    assert payload["messages"][0]["time"] == "10:00"


def test_merge_and_reorganize_preserve_dual_anchors(tmp_path):
    rows = []
    for kind, exporter in (("private", private), ("group", group)):
        row = sample(kind)
        if kind == "group":
            row["imported_at"] = "2026-09-23T10:00:00+08:00"
        rows.append(row)
        source = tmp_path / f"{kind}.json"
        source.write_text(json.dumps([row]))
        images = tmp_path / "images"
        image_for(row, images)
        exporter.export_dataset(source, images, tmp_path / kind, eval_ratio=0)
    merged = tmp_path / "merged"
    # A stale schedule annotation must never override the actual SFT target.
    schedule = tmp_path / "private/annotations_schedule.json"
    teacher = schedule.with_name("annotations_teacher.json")
    teacher.write_bytes(schedule.read_bytes())
    schedule.write_text(json.dumps({"private_demo": {"items": []}}))
    merge.merge_exports(tmp_path / "private", tmp_path / "group", merged)
    contexts, past_due = {}, {}
    labels, records, _ = organize.load_existing_llamafactory(
        [merged], contexts=contexts, past_due=past_due
    )
    assert set(past_due) == {"group_demo"}

    assert set(contexts) == set(labels) == {"group_demo", "private_demo"}
    # Later import of one row must not revive the previously active task.
    rows[0]["imported_at"] = "2026-09-24T00:00:00+08:00"
    updated = tmp_path / "organized"
    for row in rows:
        image_for(row, updated / "images")
    organize.build_dataset(
        [rows[0]],
        [],
        labels,
        records,
        updated,
        seed=42,
        eval_ratio=0,
        existing_contexts=contexts,
        existing_past_due=past_due,
    )
    output_labels = json.loads((updated / "annotations.json").read_text())
    assert set(json.loads((updated / "past_due_review.json").read_text())) == {
        "group_demo",
        "private_demo",
    }

    assert output_labels["private_demo"] == {"items": []}
    assert output_labels["group_demo"] == labels["group_demo"]
    new_contexts = json.loads((updated / "time_context.json").read_text())
    assert new_contexts["private_demo"]["imported_at"] == rows[0]["imported_at"]
    assert new_contexts["group_demo"] == contexts["group_demo"]
    organize.validate_output(updated, expected=2)
    teacher.unlink()
    with pytest.raises(ValueError, match="答案与标注不一致"):
        merge.merge_exports(tmp_path / "private", tmp_path / "group", merged)
