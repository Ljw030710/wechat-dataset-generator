"""Clock boundaries, generated defaults, reproducibility and source safety."""

import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import dataset_generation as generation
import export_llamafactory_dataset as exporter
import run_pipeline
import time_anchors as clocks

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ROWS = {
    row["conversation_id"]: row
    for kind in ("private", "group")
    for row in json.loads((EXAMPLES / f"time_{kind}.json").read_text())
}


def test_examples_at_import():
    expected = {
        "time_pair_before": [("2026-12-23", "15:00")],
        "time_pair_after": [],
        "time_midnight": [("2026-05-09", "09:00")],
        "time_new_year": [("2027-01-01", "10:00")],
        "time_unscheduled": [(None, None)],
        "time_unreliable": [(None, None)],
        "time_partial_expiry": [("2026-04-16", "16:00")],
        "time_rescheduled": [("2026-08-13", "20:00")],
        "time_date_only": [("2026-11-28", None)],
        "time_cancelled": [],
        "time_owners": [("2026-02-28", "21:00"), ("2026-03-01", "14:00")],
    }
    assert ROWS.keys() == expected.keys()
    for name, row in ROWS.items():
        generation.validate_conversation(
            row, "group" if "group_name" in row else "private"
        )
        assert [
            (it["date"], it["time"]) for it in clocks.project(row)["items"]
        ] == expected[name]
        context = clocks.context_for(row)
        text = context.prompt(exporter.DEFAULT_USER_PROMPT)
        assert clocks.valid_prompt(text, exporter.DEFAULT_USER_PROMPT)
        assert "schedule" not in text
        assert clocks.stamp(clocks.stamp(row)) == clocks.stamp(row)
    assert clocks.render_id(ROWS["time_pair_before"]) == clocks.render_id(
        ROWS["time_pair_after"]
    )


def test_wrong_base_day_detected():
    row = copy.deepcopy(ROWS["time_midnight"])
    row["schedule"][0]["date"] = "2026-05-10"
    with pytest.raises(ValueError, match="发言当日"):
        generation.validate_conversation(row, "private")


def test_exact_time_and_zone_conversion():
    row = ROWS["time_pair_before"]
    equal = clocks.stamp(row, imported_at="2026-12-23T07:00:00Z")
    assert clocks.project(equal)["items"]
    assert equal["imported_at"] == "2026-12-23T15:00:00+08:00"
    assert not clocks.project(
        clocks.stamp(row, imported_at="2026-12-23T07:00:01Z")
    )["items"]
    tomorrow = clocks.stamp(
        ROWS["time_date_only"], imported_at="2026-11-29T00:00:00+08:00"
    )
    assert clocks.project(tomorrow) == {"items": []}


@pytest.mark.parametrize(
    "fields",
    [
        {"captured_at": "2026-12-21T01:10:00+08:00"},
        {"imported_at": "2026-12-21T09:00:00+08:00"},
        {"imported_at": "2026-12-24T14:00"},
        {"timezone": "Invalid/Unknown"},
        {"conversation_anchor_datetime": "2026-12-23T14:55:00+08:00"},
        {"anchor_reliable": "false"},
        {"anchor_reliable": True, "conversation_anchor_datetime": None},
    ],
)
def test_clock_errors(fields):
    with pytest.raises(ValueError):
        clocks.context_for({**ROWS["time_pair_before"], **fields})


def test_unreliable_anchor_does_not_borrow_other_speakers_date():
    row = copy.deepcopy(ROWS["time_unreliable"])
    row["schedule"][0].update(date="2026-09-07", time="14:00", note="")
    white = next(
        m for m in row["messages"] if m["speaker"] != row["participants"][0]
    )
    white["text"] = "我的收据编号是2026-09-07。"
    expected = {
        "title": "送台灯去修",
        "date": None,
        "time": None,
        "note": "明天下午两点",
    }
    assert clocks.project(row) == {"items": [expected]}
    row["schedule"][0].update(date=None, time=None)
    assert clocks.project(row) == {"items": [expected]}
    prompt = clocks.context_for(row).prompt(exporter.DEFAULT_USER_PROMPT)
    assert '"conversation_anchor_datetime":null' in prompt
    assert '"captured_at":null' in prompt


def test_visible_full_date_survives_unknown_chat_day():
    row = copy.deepcopy(ROWS["time_unreliable"])
    row["schedule"][0].update(date="2027-01-01", time="14:00", note="")
    next(m for m in row["messages"] if "台灯去修" in m["text"])["text"] = (
        "我2027年1月1日下午两点送台灯去修。"
    )
    assert clocks.project(row)["items"][0]["date"] == "2027-01-01"


def test_seed_independent_of_targets_and_resume(tmp_path):
    example = json.loads((EXAMPLES / "private_demo.json").read_text())[0]
    stamped = clocks.stamp(example, "mixed", seed=8)
    assert (
        clocks.stamp(dict(example, schedule=[]), "mixed", seed=8)["imported_at"]
        == stamped["imported_at"]
    )
    write = tmp_path / "raw.json"
    callback = Mock(return_value=example)
    for _ in range(2):
        rows = generation.generate_dataset(
            "private", 1, write, generator=callback, client=Mock(), seed=8
        )
        assert rows == [stamped]
    assert callback.call_count == 1


def test_pipeline_real_png_and_reimport(tmp_path):
    src = EXAMPLES / "private_demo.json"
    initial = src.read_bytes()
    files = []
    for name, stamp in (("before", "14:59"), ("after", "15:01")):
        out = tmp_path / name
        assert (
            run_pipeline.main(
                [
                    "private",
                    "--source",
                    str(src),
                    "--imported-at",
                    f"2026-09-21T{stamp}:00+08:00",
                    "-o",
                    str(out),
                ]
            )
            == 0
        )
        files.append((out / "images/private_demo.png").read_bytes())
        labels = json.loads(
            (out / "llamafactory/annotations_schedule.json").read_text()
        )
        assert bool(labels["private_demo"]["items"]) == (name == "before")
    assert initial == src.read_bytes() and files[0] == files[1]


@pytest.mark.parametrize(
    "fields",
    [
        {"time": "18:00", "date": None},
        {"time": "1:00"},
        {"time": "24:00"},
        {"date": "2025-02-29"},
        {"date": "2025-8-8"},
        {"title": " "},
        {"date": "2025-12-23", "note": "好" * 121},
        {"title": "好" * 61},
        {"extra": 1},
    ],
)
def test_strict_target(fields):
    item = {
        "title": "寄资料",
        "date": "2026-12-23",
        "time": "18:00",
        "note": None,
    }
    with pytest.raises(ValueError):
        clocks.validate_target({"items": [{**item, **fields}]})


def test_pair_export_only_changes_import_and_answer(tmp_path):
    import rebuild_time_dataset

    row = ROWS["time_pair_before"]
    counts = rebuild_time_dataset.write_pairs(
        tmp_path, [row], {row["conversation_id"]: "eval"}
    )
    assert counts == {"train": 0, "eval": 1}
    assert (tmp_path / "clock_pairs_train.jsonl").read_text() == ""
    before, after = [
        json.loads(line)
        for line in (tmp_path / "clock_pairs_eval.jsonl")
        .read_text()
        .splitlines()
    ]
    assert before["images"] == after["images"]
    early, late = [
        json.loads(
            r["messages"][0]["content"]
            .splitlines()[1]
            .removeprefix("时间信息 ")
        )
        for r in (before, after)
    ]
    assert early.pop("imported_at") < late.pop("imported_at")
    assert early == late
    assert len(json.loads(before["messages"][1]["content"])["items"]) == 1
    assert json.loads(after["messages"][1]["content"]) == {"items": []}
