"""Exercise the pixels, clocks and pairing information of real screenshots."""

from datetime import datetime
from datetime import timedelta

import pytest
from PIL import Image
from PIL import ImageDraw

import time_anchors
import wechat_screenshot as renderer


def sample():
    return {
        "conversation_id": "midnight",
        "topic": "交接",
        "participants": ["陈宁", "周禾"],
        "messages": [
            {
                "speaker": "陈宁",
                "text": "明早九点我寄",
                "time": "2026-12-31 23:58",
            },
            {
                "speaker": "周禾",
                "text": "好，寄出说一声",
                "time": "2027-01-01 00:02",
            },
        ],
        "schedule": [],
        "timezone": "Asia/Shanghai",
        "anchor_reliable": True,
        "anchor_source": "visible_chat_timestamp",
        "conversation_anchor_datetime": "2027-01-01T00:02:00+08:00",
        "captured_at": "2027-01-01T00:07:00+08:00",
        "imported_at": "2027-01-01T08:05:00+08:00",
    }


@pytest.fixture
def drawn(monkeypatch):
    calls = []
    original = ImageDraw.ImageDraw.text

    def record(draw, xy, text, *args, **kwargs):
        calls.append(text)
        return original(draw, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    return calls


def render(row, tmp_path, *, speaker=None, width=600):
    (path,) = renderer.generate_batch(
        [row],
        tmp_path,
        width=width,
        font_path=renderer.resolve_font(),
        cli_self=speaker,
        background=(237, 237, 237),
        avatar_sheet=renderer.DEFAULT_AVATAR_SHEET,
        fixed_height=round(renderer.IOS_SCREEN_RATIO * width),
    )
    with Image.open(path) as image:
        image.load()
        return image.copy()


def test_midnight_capture_is_independent_of_import(tmp_path, drawn):
    row = sample()
    shot = render(row, tmp_path)
    assert drawn[0] == "00:07"
    assert "2026年12月31日 23:58" in drawn
    assert "2027年1月1日 00:02" in drawn
    assert not any("08:05" in line for line in drawn)
    assert shot.info["bubbletodo_render_id"] == time_anchors.render_id(row)
    row["conversation_id"] = "same_capture_late_import"
    row["imported_at"] = "2028-02-01T14:31:00+08:00"
    repeated = render(row, tmp_path)
    assert repeated.tobytes() == shot.tobytes()
    assert repeated.info == shot.info


def test_unreliable_date_hidden_and_non_default_side_marked(tmp_path, drawn):
    row = sample()
    row.update(
        anchor_reliable=False,
        anchor_source="import_fallback",
        conversation_anchor_datetime=None,
    )
    image = render(row, tmp_path, speaker="周禾")
    assert {"00:07", "23:58", "00:02"} <= set(drawn)
    assert not any("月" in line or "年" in line for line in drawn)
    assert image.info["bubbletodo_render_id"] == "different-speaker"


def test_legacy_clock_only_still_renders(tmp_path, drawn):
    source = sample()
    row = {key: source[key] for key in ("participants", "messages")}
    for msg in row["messages"]:
        msg["time"] = msg["time"][-5:]
    image = render(row, tmp_path)
    assert drawn[0] == "00:02"
    assert "bubbletodo_render_id" not in image.info


@pytest.mark.parametrize("width", [600, 900])
def test_busy_chat_fits_without_losing_time_chips_or_last_message(
    tmp_path, drawn, width
):
    row = sample()
    row["participants"].append("林悦")
    row["group_name"] = "摄影群"
    start = datetime(2026, 12, 21, 0, 2)
    row["messages"] = [
        {
            "speaker": row["participants"][i % 3],
            "text": "午休我会骑车回家，先去街角看看有没有合适的相框。",
            "time": (start + timedelta(days=i)).strftime("%Y-%m-%d %H:%M"),
        }
        for i in range(12)
    ]
    row["messages"][-1]["text"] = "不用买相框了"
    render(row, tmp_path, width=width)
    assert sum("年" in line for line in drawn) == 12
    assert "不用买相框了" in drawn


def test_invalid_time_order_rejected_before_png(tmp_path):
    row = sample()
    row["captured_at"] = "2026-12-31T23:59:00+08:00"
    with pytest.raises(ValueError):
        render(row, tmp_path)
    assert not list(tmp_path.glob("*.png"))
