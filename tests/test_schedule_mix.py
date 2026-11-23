import copy
import json
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

import dataset_generation
import export_llamafactory_dataset as private_export
import generate_group_dataset
import generate_private_dataset
import run_pipeline
import schedule_evidence


def test_parse_and_allocate_schedule_mix() -> None:
    mix = dataset_generation.parse_schedule_mix(
        dataset_generation.DEFAULT_SCHEDULE_MIX
    )
    assert dataset_generation.choose_schedule_count(1, mix) == 1

    first_20 = Counter(
        dataset_generation.choose_schedule_count(i, mix) for i in range(1, 21)
    )
    assert first_20 == {1: 11, 0: 4, 2: 4, 3: 1}

    first_1000 = Counter(
        dataset_generation.choose_schedule_count(i, mix) for i in range(1, 1001)
    )
    assert first_1000 == {1: 550, 0: 200, 2: 200, 3: 50}


@pytest.mark.parametrize(
    "bad",
    ["", "   ", "bad", "4:1", "1:-0.2", "0:0,1:0", "1:0.5,1:0.5", "1:nan"],
)
def test_parse_schedule_mix_rejects_invalid_specs(bad: str) -> None:
    with pytest.raises(ValueError, match="--mix"):
        dataset_generation.parse_schedule_mix(bad)


def test_negative_scenario_rotation() -> None:
    labels = [
        dataset_generation.negative_scenario_guidance(i)[0] for i in range(1, 6)
    ]
    assert labels == [
        "只是闲聊",
        "提议后被拒绝",
        "已取消",
        "只有白色方的安排",
        "时间没说定",
    ]
    assert dataset_generation.negative_scenario_guidance(6)[0] == "只是闲聊"


def test_brief_contracts_support_zero_and_multi_schedules() -> None:
    names = ["林悦", "陈宁"]
    assert (
        generate_private_dataset.private_schedule_brief_contract(
            {"confirmed_schedule": []}, names, expected_count=0
        )
        == []
    )
    with pytest.raises(ValueError, match="空数组"):
        generate_private_dataset.private_schedule_brief_contract(
            {"confirmed_schedule": {"owner": "林悦"}}, names, expected_count=0
        )

    two_items = [
        {
            "owner": "林悦",
            "task": "去书店取画册",
            "date": "2026-09-21",
            "time": "15:00",
            "note": "书店门口",
        },
        {
            "owner": "林悦",
            "task": "去打印店取海报",
            "date": "2026-09-22",
            "time": "10:00",
            "note": "",
        },
    ]
    assert (
        len(
            generate_private_dataset.private_schedule_brief_contract(
                {"confirmed_schedule": two_items}, names, expected_count=2
            )
        )
        == 2
    )
    same_slot = copy.deepcopy(two_items)
    same_slot[1]["date"] = same_slot[0]["date"]
    same_slot[1]["time"] = same_slot[0]["time"]
    with pytest.raises(ValueError, match="不能完全相同"):
        generate_private_dataset.private_schedule_brief_contract(
            {"confirmed_schedule": same_slot}, names, expected_count=2
        )

    group_names = ["林悦", "陈宁", "周禾"]
    assert (
        generate_group_dataset.group_schedule_brief_contract(
            {"confirmed_schedule": []}, group_names, expected_count=0
        )
        == []
    )
    assert (
        len(
            generate_group_dataset.group_schedule_brief_contract(
                {"confirmed_schedule": two_items},
                group_names,
                expected_count=2,
            )
        )
        == 2
    )


def _private_demo() -> dict:
    return json.loads(
        (
            Path(__file__).resolve().parents[1] / "examples/private_demo.json"
        ).read_text(encoding="utf-8")
    )[0]


def test_training_validators_support_zero_and_multi_schedules() -> None:
    empty_row = _private_demo()
    empty_row["schedule"] = []
    dataset_generation.validate_private_training_schedule(
        empty_row, expected_count=0
    )
    with pytest.raises(ValueError, match="空数组"):
        dataset_generation.validate_private_training_schedule(
            _private_demo(), expected_count=0
        )

    multi_row = _private_demo()
    multi_row["messages"][7]["text"] = "后天上午十点我再去打印店取海报。"
    multi_row["schedule"] = [
        {
            "date": "2026-09-21",
            "owner": "林悦",
            "task": "在书店门口碰面取回画册",
            "time": "15:00",
            "note": "",
        },
        {
            "date": "2026-09-22",
            "owner": "林悦",
            "task": "去打印店取海报",
            "time": "10:00",
            "note": "",
        },
    ]
    dataset_generation.validate_private_training_schedule(
        multi_row, expected_count=2
    )

    duplicate_slot = copy.deepcopy(multi_row)
    duplicate_slot["schedule"][1]["date"] = "2026-09-21"
    duplicate_slot["schedule"][1]["time"] = "15:00"
    with pytest.raises(ValueError, match="不能完全相同"):
        dataset_generation.validate_private_training_schedule(
            duplicate_slot, expected_count=2
        )


def test_schedule_evidence_reverse_and_multi_item_audit() -> None:
    empty_row = _private_demo()
    empty_row["schedule"] = []
    client = Mock()
    client.complete.return_value = {
        "supported": True,
        "issues": [],
        "evidence": {
            "reason": [
                {"message_index": 1, "quote": empty_row["messages"][0]["text"]}
            ]
        },
    }
    schedule_evidence.validate_schedule_evidence(client, empty_row)
    assert "反向证据核验员" in client.complete.call_args.args[0]

    client.complete.return_value = {
        "supported": True,
        "issues": [],
        "evidence": {"reason": [{"message_index": 1, "quote": "不存在的话"}]},
    }
    with pytest.raises(ValueError, match="原话"):
        schedule_evidence.validate_schedule_evidence(client, empty_row)

    multi_row = _private_demo()
    multi_row["messages"][7]["text"] = "后天上午十点去打印店取海报，带U盘。"
    multi_row["schedule"] = [
        {
            "date": "2026-09-21",
            "owner": "林悦",
            "task": "在书店门口碰面取回画册",
            "time": "15:00",
            "note": "",
        },
        {
            "date": "2026-09-22",
            "owner": "林悦",
            "task": "去打印店取海报",
            "time": "10:00",
            "note": "带U盘",
        },
    ]
    valid_multi = {
        "supported": True,
        "issues": [],
        "items_evidence": [
            {
                "index": 1,
                "task": [
                    {"message_index": 6, "quote": "在书店门口碰面，我取回画册"}
                ],
                "date": [{"message_index": 6, "quote": "9月21日"}],
                "time": [{"message_index": 6, "quote": "下午三点"}],
            },
            {
                "index": 2,
                "task": [{"message_index": 8, "quote": "去打印店取海报"}],
                "date": [{"message_index": 8, "quote": "后天"}],
                "time": [{"message_index": 8, "quote": "上午十点"}],
                "note": [{"message_index": 8, "quote": "带U盘"}],
            },
        ],
    }
    client.complete.return_value = valid_multi
    schedule_evidence.validate_schedule_evidence(client, multi_row)
    assert "多日程标签证据核验员" in client.complete.call_args.args[0]

    missing_second_note = copy.deepcopy(valid_multi)
    del missing_second_note["items_evidence"][1]["note"]
    client.complete.return_value = missing_second_note
    with pytest.raises(ValueError, match="第 2 项 note"):
        schedule_evidence.validate_schedule_evidence(client, multi_row)


def test_export_writes_stats_json_with_k_distribution_and_note_ratio(
    tmp_path: Path,
) -> None:
    base = _private_demo()
    rows = []
    schedules = [
        [],
        [
            {
                "date": "2026-09-21",
                "owner": "林悦",
                "task": "取画册",
                "time": "15:00",
                "note": "书店门口",
            }
        ],
        [
            {
                "date": "2026-09-21",
                "owner": "林悦",
                "task": "取画册",
                "time": "15:00",
                "note": "",
            },
            {
                "date": "2026-09-22",
                "owner": "林悦",
                "task": "取海报",
                "time": "10:00",
                "note": "带U盘",
            },
        ],
    ]
    images = tmp_path / "images"
    images.mkdir()
    for idx, sched in enumerate(schedules):
        row = copy.deepcopy(base)
        row["conversation_id"] = f"mix_sample_{idx}"
        row["schedule"] = sched
        rows.append(row)
        Image.new("RGB", (8, 8)).save(images / f"mix_sample_{idx}.png")

    source = tmp_path / "source.json"
    source.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    output = tmp_path / "export"
    train_count, eval_count = private_export.export_dataset(
        source, images, output, eval_ratio=0.1, seed=42
    )
    stats = json.loads((output / "stats.json").read_text(encoding="utf-8"))
    assert stats == {
        "total": 3,
        "train": train_count,
        "eval": eval_count,
        "schedule_count_distribution": {"0": 1, "1": 1, "2": 1, "3": 0},
        "total_schedule_items": 3,
        "non_empty_note_count": 2,
        "non_empty_note_ratio": round(2 / 3, 4),
    }


def test_run_pipeline_validates_mix_and_rejects_source_with_mix(
    monkeypatch,
) -> None:
    with pytest.raises(SystemExit) as error:
        run_pipeline.main(
            ["private", "--source", "existing.json", "--mix", "1:1"]
        )
    assert error.value.code == 2

    factory = Mock()
    monkeypatch.setattr(
        run_pipeline.dataset_generation, "build_generation_client", factory
    )
    assert run_pipeline.main(["private", "--mix", "9:1"]) == 1
    factory.assert_not_called()
