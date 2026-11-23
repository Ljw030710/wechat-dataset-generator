import copy
import datetime
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import dataset_generation
import date_expressions
import schedule_evidence


@pytest.mark.parametrize(
    ("text", "base", "expected"),
    [
        (
            "今天下午三点见",
            datetime.date(2026, 9, 20),
            {datetime.date(2026, 9, 20)},
        ),
        (
            "明天上午九点半我来拿",
            datetime.date(2026, 9, 20),
            {datetime.date(2026, 9, 21)},
        ),
        (
            "后天晚上七点见",
            datetime.date(2026, 9, 20),
            {datetime.date(2026, 9, 22)},
        ),
        (
            "大后天下午两点送去",
            datetime.date(2026, 9, 20),
            {datetime.date(2026, 9, 23)},
        ),
        # 跨月相对日期
        (
            "明天上午十点",
            datetime.date(2026, 9, 30),
            {datetime.date(2026, 10, 1)},
        ),
        (
            "后天下午三点",
            datetime.date(2026, 1, 30),
            {datetime.date(2026, 2, 1)},
        ),
        # 跨年相对日期
        (
            "明天上午十点见",
            datetime.date(2026, 12, 31),
            {datetime.date(2027, 1, 1)},
        ),
        (
            "大后天中午十二点",
            datetime.date(2026, 12, 30),
            {datetime.date(2027, 1, 2)},
        ),
        # 闰年 2 月 29 日
        (
            "明天九点出发",
            datetime.date(2028, 2, 28),
            {datetime.date(2028, 2, 29)},
        ),
        (
            "2月29日下午三点见",
            datetime.date(2028, 2, 20),
            {datetime.date(2028, 2, 29)},
        ),
        (
            "2月29日下午三点见",
            datetime.date(2025, 3, 1),
            {datetime.date(2028, 2, 29)},
        ),
        ("2月30日下午三点见", datetime.date(2026, 2, 1), set()),
        # 跨年显式月日
        (
            "1月4日下午三点碰面",
            datetime.date(2026, 12, 30),
            {datetime.date(2027, 1, 4)},
        ),
        (
            "1月5号上午十点去",
            datetime.date(2026, 12, 28),
            {datetime.date(2027, 1, 5)},
        ),
        (
            "2027年1月3日下午两点",
            datetime.date(2026, 12, 30),
            {datetime.date(2027, 1, 3)},
        ),
        (
            "2027-01-03 14:00 见面",
            datetime.date(2026, 12, 30),
            {datetime.date(2027, 1, 3)},
        ),
        # 周几：不含当天，当天同星期视为有歧义并拒绝
        (
            "周三下午两点见",
            datetime.date(2026, 11, 23),
            {datetime.date(2026, 11, 25)},
        ),
        (
            "星期天晚上七点",
            datetime.date(2026, 11, 23),
            {datetime.date(2026, 11, 29)},
        ),
        (
            "礼拜六上午十点",
            datetime.date(2026, 11, 23),
            {datetime.date(2026, 11, 28)},
        ),
        ("周日晚上七点见", datetime.date(2026, 11, 29), set()),
        ("周一下午三点见", datetime.date(2026, 11, 23), set()),
        # 下周X：下一个自然周（周一开始）
        (
            "下周一上午十点交材料",
            datetime.date(2026, 12, 30),
            {datetime.date(2027, 1, 4)},
        ),
        (
            "下周一上午十点交材料",
            datetime.date(2026, 11, 29),
            {datetime.date(2026, 11, 30)},
        ),
        (
            "下星期五下午四点",
            datetime.date(2026, 11, 23),
            {datetime.date(2026, 12, 4)},
        ),
        (
            "下礼拜天晚上八点",
            datetime.date(2026, 11, 23),
            {datetime.date(2026, 12, 6)},
        ),
        # 本周X / 这周X：仅接受同自然周内晚于当天
        (
            "本周五下午两点",
            datetime.date(2026, 11, 23),
            {datetime.date(2026, 11, 27)},
        ),
        ("这周一晚上七点", datetime.date(2026, 11, 23), set()),
        # 上周X 和模糊词“明后天”不解析为明确日期
        ("上周三去过一次", datetime.date(2026, 11, 23), set()),
        ("我明后天都要开会", datetime.date(2026, 11, 23), set()),
    ],
)
def test_resolve_date_mentions(
    text: str, base: datetime.date, expected: set[datetime.date]
) -> None:
    assert date_expressions.resolve_date_mentions(text, base) == expected


def test_date_style_distribution_is_40_30_30() -> None:
    styles = [date_expressions.choose_date_style(i) for i in range(1, 1001)]
    assert styles.count("absolute") == 400
    assert styles.count("relative") == 300
    assert styles.count("weekday") == 300


def test_training_validators_accept_relative_and_weekday_dates() -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    private_row = json.loads(
        (examples / "private_demo.json").read_text(encoding="utf-8")
    )[0]
    # 2026-09-20 is Sunday; 2026-09-21 is Monday ("明天" or "下周一").
    rel_row = copy.deepcopy(private_row)
    rel_row["messages"][5]["text"] = (
        "那明天下午三点在书店门口碰面，我取回画册。"
    )
    dataset_generation.validate_private_training_schedule(rel_row)

    weekday_row = copy.deepcopy(private_row)
    weekday_row["messages"][5]["text"] = (
        "那下周一下午三点在书店门口碰面，我取回画册。"
    )
    dataset_generation.validate_private_training_schedule(weekday_row)

    # Ambiguous same-day weekday ("周日" spoken on Sunday) must fail.
    ambiguous_row = copy.deepcopy(private_row)
    ambiguous_row["schedule"][0]["date"] = "2026-09-20"
    ambiguous_row["schedule"][0]["time"] = "18:00"
    ambiguous_row["messages"][5]["text"] = (
        "那周日下午六点在书店门口碰面，我取回画册。"
    )
    with pytest.raises(ValueError, match="M月D日"):
        dataset_generation.validate_private_training_schedule(ambiguous_row)


def test_evidence_audit_includes_message_date_without_clock_time() -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    row = json.loads(
        (examples / "private_demo.json").read_text(encoding="utf-8")
    )[0]
    row["messages"][5]["text"] = "那明天下午三点在书店门口碰面，我取回画册。"
    client = Mock()
    client.complete.return_value = {
        "supported": True,
        "issues": [],
        "evidence": {
            "task": [
                {"message_index": 6, "quote": "在书店门口碰面，我取回画册"}
            ],
            "date": [{"message_index": 6, "quote": "明天"}],
            "time": [{"message_index": 6, "quote": "下午三点"}],
            "note": [{"message_index": 6, "quote": "书店门口"}],
        },
    }
    schedule_evidence.validate_schedule_evidence(client, row)
    sent = json.loads(client.complete.call_args.args[1])
    assert sent["messages"][5]["date"] == "2026-09-20"
    assert "time" not in sent["messages"][5]


def test_green_text_accepts_liang_dian_chinese_clock() -> None:
    assert dataset_generation.green_text_has_explicit_time(
        "明天下午两点我去修车行", "14:00"
    )
    assert dataset_generation.green_text_has_explicit_time(
        "明天下午两点半见", "14:30"
    )
    assert dataset_generation.green_text_has_explicit_time(
        "凌晨两点落地", "02:00"
    )
