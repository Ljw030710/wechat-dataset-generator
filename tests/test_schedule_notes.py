import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import dataset_generation
import export_group_llamafactory_dataset as group_export
import export_llamafactory_dataset as private_export
import schedule_evidence


def _load_demo(kind: str) -> dict:
    return json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "examples"
            / f"{kind}_demo.json"
        ).read_text(encoding="utf-8")
    )[0]


@pytest.mark.parametrize(
    ("kind", "exporter"),
    [("private", private_export), ("group", group_export)],
)
def test_schedule_note_propagates_and_legacy_without_note_still_works(
    kind: str, exporter
) -> None:
    legacy = _load_demo(kind)
    legacy["schedule"][0].pop("note", None)
    assert "note" not in legacy["schedule"][0]
    dataset_generation.validate_conversation(legacy, kind)
    assert exporter.label_from_schedule(legacy)["items"][0]["note"] == ""

    with_note = copy.deepcopy(legacy)
    with_note["schedule"][0]["note"] = "带画稿"
    dataset_generation.validate_conversation(with_note, kind)
    assert (
        exporter.label_from_schedule(with_note)["items"][0]["note"] == "带画稿"
    )


def test_training_schedule_rejects_ungrounded_note() -> None:
    private_row = _load_demo("private")
    private_row["schedule"][0]["note"] = "咖啡店旁边"
    dataset_generation.validate_private_training_schedule(private_row)

    private_row["schedule"][0]["note"] = "带身份证原件"
    with pytest.raises(ValueError, match="schedule\\.note"):
        dataset_generation.validate_private_training_schedule(private_row)

    group_row = _load_demo("group")
    group_row["schedule"][0]["note"] = "透明胶"
    with pytest.raises(ValueError, match="schedule\\.note"):
        dataset_generation.validate_group_training_schedule(group_row)

    group_row["messages"][9]["text"] = "好，我带着透明胶一起去。"
    dataset_generation.validate_group_training_schedule(group_row)


def test_evidence_audit_requires_green_quote_for_nonempty_note() -> None:
    row = _load_demo("private")
    row["schedule"][0]["note"] = "咖啡店旁边"

    missing_note_evidence = {
        "supported": True,
        "issues": [],
        "evidence": {
            field: [{"message_index": 6, "quote": row["messages"][5]["text"]}]
            for field in ("task", "date", "time")
        },
    }
    client = Mock()
    client.complete.return_value = missing_note_evidence
    with pytest.raises(ValueError, match="note 缺少原话引用"):
        schedule_evidence.validate_schedule_evidence(client, row)

    white_only_note = copy.deepcopy(missing_note_evidence)
    white_only_note["evidence"]["note"] = [
        {"message_index": 7, "quote": "门口那家咖啡店旁边"}
    ]
    client.complete.return_value = white_only_note
    with pytest.raises(ValueError, match="note 必须有绿色消息"):
        schedule_evidence.validate_schedule_evidence(client, row)

    valid_with_note = copy.deepcopy(missing_note_evidence)
    valid_with_note["evidence"]["note"] = [
        {"message_index": 8, "quote": "就在咖啡店旁边等"}
    ]
    client.complete.return_value = valid_with_note
    schedule_evidence.validate_schedule_evidence(client, row)
