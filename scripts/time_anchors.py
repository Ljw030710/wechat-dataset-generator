"""Two clocks for BubbleTodo labels and a separate screenshot capture timestamp."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import re
from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo
from zoneinfo import ZoneInfoNotFoundError

from PIL import Image

import date_expressions

DEFAULT_ZONE = "Asia/Shanghai"
FIELDS = frozenset(
    {
        "conversation_anchor_datetime",
        "imported_at",
        "captured_at",
        "anchor_source",
        "anchor_reliable",
        "timezone",
    }
)
RENDER_KEY = "bubbletodo_render_id"
PREFIX = "<image>截图对应的当前日期是 "
# '当前' always means import, even if the image was captured much earlier.
RULE = (
    "按每条发言当日理解“今天、明天、下周”，跨午夜时分开算。"
    "以 imported_at 判断是否过期，截图顶栏仅为拍摄时钟。"
    "只保留本人最终仍需执行的事项，已完成、已取消、被替代或已过期的跳过。"
    "只有日期时保留当天，time 填 null。无可靠日期时 date 和 time 都填 null，"
    "把无法换算的时间原话保留在 note。不得按导入日猜测聊天日。"
)


def has_anchors(row: dict) -> bool:
    """Return whether the source supplies any explicit timing metadata."""
    return not FIELDS.isdisjoint(row)


def _local(value: dt.datetime, zone: ZoneInfo) -> dt.datetime:
    """Reject nonexistent/ambiguous wall-clock labels, e.g. a DST jump."""
    stamp = value.replace(tzinfo=zone)
    if (
        stamp.utcoffset() != stamp.replace(fold=1).utcoffset()
        or stamp.astimezone(dt.UTC).astimezone(zone).replace(tzinfo=None)
        != value
    ):
        raise ValueError(f"当地时间不存在或有歧义：{value} {zone}")
    return stamp


def _read(value: object, zone: ZoneInfo, field: str) -> dt.datetime:
    if not isinstance(value, str):
        raise ValueError(f"{field} 必须是带时区的 ISO 8601 时间")
    try:
        stamp = dt.datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{field} 必须是带时区的 ISO 8601 时间") from error
    if stamp.tzinfo is None:
        raise ValueError(f"{field} 必须带时区")
    return stamp.astimezone(zone)


def _json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


@dataclass(frozen=True)
class TimeContext:
    """Conversation dates resolve phrases. Import decides whether to schedule."""

    last_message: dt.datetime
    captured_at: dt.datetime
    imported_at: dt.datetime
    timezone: str
    reliable: bool
    source: str

    def as_dict(self) -> dict[str, Any]:
        """Return only the input metadata permitted by the extraction task."""
        return {
            "conversation_anchor_datetime": self.last_message.isoformat()
            if self.reliable
            else None,
            "anchor_source": self.source,
            "anchor_reliable": self.reliable,
            "imported_at": self.imported_at.isoformat(),
            "captured_at": self.captured_at.isoformat(),
            "timezone": self.timezone,
        }

    def prompt(self, default_user_prompt: str) -> str:
        """Include both clocks, without target fields or hidden message dates."""
        body = default_user_prompt.removeprefix("<image>")
        data = self.as_dict()
        if not self.reliable:
            # Similar to a photo with missing date metadata.
            data["captured_at"] = None
        first = (
            PREFIX
            if self.last_message.date() == self.imported_at.date()
            and self.reliable
            else "<image>导入时的当前日期是 "
        )
        return (
            f"{first}{self.imported_at.date()}。\n"
            f"时间信息 {_json(data)}\n{RULE}\n{body}"
        )


def context_for(row: dict) -> TimeContext:
    """Read local message times and validate message ≤ capture ≤ import.

    Legacy undated metadata means immediate capture/import, never wall time.
    """
    timezone = row.get("timezone", DEFAULT_ZONE)
    try:
        if not isinstance(timezone, str):
            raise ValueError("时区必须为字符串")
        zone = ZoneInfo(timezone)
    except (ValueError, ZoneInfoNotFoundError) as error:
        raise ValueError(f"无效 timezone：{timezone}") from error
    try:
        times = [
            _local(dt.datetime.strptime(m["time"], "%Y-%m-%d %H:%M"), zone)
            for m in row["messages"]
        ]
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(
            f"消息时间须为当地 YYYY-MM-DD HH:MM：{error}"
        ) from error
    if not times or times != sorted(times):
        raise ValueError("消息时间必须存在且按先后顺序排列")
    last = times[-1]
    anchor = row.get("conversation_anchor_datetime", last.isoformat())
    reliable = row.get("anchor_reliable", anchor is not None)
    if not isinstance(reliable, bool):
        raise ValueError("anchor_reliable 必须是布尔值")
    if reliable:
        if _read(anchor, zone, "conversation_anchor_datetime") != last:
            raise ValueError(
                "conversation_anchor_datetime 必须与最后一条消息时间一致"
            )
    elif row.get("conversation_anchor_datetime") is not None:
        raise ValueError("不可靠的 conversation_anchor_datetime 应为空")
    source = row.get(
        "anchor_source",
        "visible_chat_timestamp" if reliable else "import_fallback",
    )
    if source not in (
        ("visible_chat_timestamp", "user_confirmed", "photo_metadata")
        if reliable
        else ("import_fallback",)
    ):
        raise ValueError("anchor_source 与 anchor_reliable 不一致")
    captured = _read(
        row.get("captured_at", last.isoformat()), zone, "captured_at"
    )
    imported = _read(
        row.get("imported_at", captured.isoformat()), zone, "imported_at"
    )
    if not last.timestamp() <= captured.timestamp() <= imported.timestamp():
        raise ValueError("必须满足 最后消息 ≤ captured_at ≤ imported_at")
    return TimeContext(last, captured, imported, timezone, reliable, source)


def valid_prompt(prompt: str, default_user_prompt: str) -> bool:
    """Check a dual-clock prompt against its canonical, validated metadata."""
    try:
        raw = prompt.split("\n", 2)[1].removeprefix("时间信息 ")
        data = json.loads(raw)
        if not isinstance(data, dict) or set(data) != FIELDS:
            return False
        zone = ZoneInfo(data["timezone"])
        if data["anchor_reliable"] is False:
            data["captured_at"] = data["imported_at"]
        last = _read(
            data["conversation_anchor_datetime"] or data["captured_at"],
            zone,
            "anchor",
        )
        data["messages"] = [{"time": last.strftime("%Y-%m-%d %H:%M")}]
        return context_for(data).prompt(default_user_prompt) == prompt
    except (AttributeError, IndexError, TypeError, ValueError, KeyError):
        return False


def _digest(obj: object) -> str:
    return hashlib.sha256(_json(obj).encode()).hexdigest()


def group_id(row: dict) -> str:
    """Keep all import offsets for a conversation in one split."""
    names = [
        re.split(r"[（(]", s, maxsplit=1)[0].strip()
        for s in row["participants"]
    ]
    return _digest(
        [
            (names.index(m["speaker"].strip()), m["text"].strip())
            for m in row["messages"]
        ]
    )


def render_id(row: dict) -> str:
    """Identify visible content independently of labels and time of import."""
    ctx = context_for(row)
    return _digest(
        {
            "v": 1,
            "group_name": (row.get("group_name") or "").strip(),
            "participants": [s.strip() for s in row["participants"]],
            "messages": [
                [m[k].strip() for k in ("speaker", "text", "time")]
                for m in row["messages"]
            ],
            "captured_at": ctx.captured_at.isoformat(),
            "reliable": ctx.reliable,
        }
    )


def verify_image(row: dict, path: pathlib.Path) -> None:
    """Allow untagged legacy screenshots only for unannotated legacy rows."""
    with Image.open(path) as image:
        actual = image.info.get(RENDER_KEY)
    if actual is None and not has_anchors(row):
        return
    if actual != render_id(row):
        raise ValueError(f"{path.name} 截图与消息或时间不匹配，请重新渲染")


def validate_target(value: Any) -> dict:
    """Require the four BubbleTodo keys and a date whenever a time exists."""
    if not isinstance(value, dict) or set(value) != {"items"}:
        raise ValueError("标签顶层字段必须只有 items")
    if not isinstance(value["items"], list) or len(value["items"]) > 8:
        raise ValueError("items 必须是数组且最多 8 项")
    items = []
    seen = set()
    for i, item in enumerate(value["items"]):
        if not isinstance(item, dict) or set(item) != {
            "title",
            "date",
            "time",
            "note",
        }:
            raise ValueError(f"items[{i}] 字段必须为 title, date, time, note")
        title, day, clock, note = (
            item[k] for k in ("title", "date", "time", "note")
        )
        if not isinstance(title, str) or not 1 <= len(title.strip()) <= 60:
            raise ValueError(f"items[{i}].title 须为 1–60 个字符")
        if note is not None and (not isinstance(note, str) or len(note) > 120):
            raise ValueError(f"items[{i}].note 须为空或不超过 120 字")
        if day is None and clock is not None:
            raise ValueError("日期为空时，时间必须为空")
        try:
            if (
                day is not None
                and dt.date.fromisoformat(day).isoformat() != day
            ):
                raise ValueError
            if clock is not None and not re.fullmatch(
                r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", clock
            ):
                raise ValueError
        except (ValueError, TypeError) as error:
            raise ValueError(f"items[{i}] 日期或时间格式错误") from error
        key = (title.strip(), day, clock)
        if key in seen:
            raise ValueError(f"items[{i}] 与前项重复")
        seen.add(key)
        items.append(
            dict(
                title=title.strip(),
                date=day,
                time=clock,
                note=note.strip() if note else note,
            )
        )
    return {"items": items}


def _source_items(row: dict) -> list[dict]:
    owner = re.split(r"[（(]", row["participants"][0], maxsplit=1)[0].strip()
    return [
        dict(
            title=s["task"],
            date=s["date"],
            time=s["time"],
            note=s.get("note", ""),
        )
        for s in row["schedule"]
        if s["owner"] == owner
    ]


def _own_messages(row: dict) -> list[dict]:
    owner = re.split(r"[（(]", row["participants"][0], maxsplit=1)[0].strip()
    return [m for m in row["messages"] if m["speaker"] == owner]


def _explicit_on_task(item: dict, own: list[dict]) -> bool:
    # A white bubble, an unrelated receipt or another task is insufficient.
    # When unsure, keep the original phrase and ask to confirm the date.
    title = item["title"]
    phrases = (
        [title]
        if len(title) < 2
        else [title[i : i + 2] for i in range(len(title) - 1)]
    )
    for message in own:
        for clause in re.split(r"[。！？；\n]", message["text"]):
            if not any(part in clause for part in phrases):
                continue
            for match in date_expressions.EXPLICIT_DATE_RE.finditer(clause):
                if (match[1] or match[4]) and any(
                    day.isoformat() == item["date"]
                    for day in date_expressions.resolve_date_mentions(
                        match[0], dt.date.min
                    )
                ):
                    return True
    return False


def _undated(item: dict, own: list[dict], count: int) -> dict:
    # Never reveal a computed calendar day when the corresponding message
    # has no trustworthy date. Prefer a curated phrase for ambiguous cases.
    note = item["note"] or ""
    if count == 1:
        phrases = re.findall(
            r"(?:大后天|明天|今天|后天|[这本下]?(?:周|星期|礼拜)[一二三四五六日天]|\d{1,2}月\d{1,2}[日号])"
            r"(?:早上|上午|中午|下午|晚上|凌晨)?(?:[0-9一二两三四五六七八九十]{1,3}(?:点半?|时|[:：]\d{2})(?:\d+分)?)?",
            " ".join(m["text"] for m in own),
        )
        if len(set(phrases)) == 1 and phrases[0] not in note:
            note = "，".join(filter(None, [phrases[0], note]))
    return dict(item, date=None, time=None, note=note or item["note"])


def separate(row: dict, label: dict | None = None) -> tuple[dict, list[dict]]:
    """Separate actionable items from elapsed commitments for optional review."""
    ctx = context_for(row)
    raw = {"items": _source_items(row)} if label is None else label
    candidates = validate_target(raw)["items"]
    own = _own_messages(row)
    # For timed raw schedules a relative date must be possible when resolved
    # on the message carrying it. Never shift it forward to match the import.
    if ctx.reliable and has_anchors(row) and label is None and candidates:
        days = {
            day.isoformat()
            for message in own
            for day in date_expressions.resolve_date_mentions(
                message["text"], dt.date.fromisoformat(message["time"][:10])
            )
        }
        if days and any(
            it["date"] and it["date"] not in days for it in candidates
        ):
            raise ValueError(
                f"{row['conversation_id']} 的日程日期与本人发言当日换算的日期不符，请核对"
            )

    keep, past = [], []
    for item in candidates:
        day, clock = item["date"], item["time"]
        if not ctx.reliable and (
            day is None or not _explicit_on_task(item, own)
        ):
            keep.append(_undated(item, own, len(candidates)))
            continue
        if day is None:
            keep.append(item)
            continue
        if clock is None:
            expired = dt.date.fromisoformat(day) < ctx.imported_at.date()
        else:
            due = _local(
                dt.datetime.fromisoformat(day + "T" + clock),
                ZoneInfo(ctx.timezone),
            )
            expired = due.timestamp() < ctx.imported_at.timestamp()
        (past if expired else keep).append(item)
    return validate_target({"items": keep}), past


def project(row: dict, label: dict | None = None) -> dict:
    """Derive strict BubbleTodo JSON using the import clock, not the host clock."""
    return separate(row, label)[0]


def stamp(
    row: dict,
    mode: str = "source",
    *,
    seed: int = 42,
    captured_at: str | None = None,
    imported_at: str | None = None,
) -> dict:
    """Materialize metadata without changing historical messages or schedule.

    Sample delays by conversation content, independent of schedule labels.
    Keep explicitly recorded times when importing an existing source.
    """
    ctx = context_for(row)
    if mode not in ("source", "mixed", "immediate"):
        raise ValueError("time-mode 必须为 source、mixed 或 immediate")
    values = ctx.as_dict()
    if mode == "mixed" and not ("captured_at" in row or "imported_at" in row):
        rand = bytes.fromhex(_digest([seed, group_id(row)]))
        # Minutes between the final message, screenshot, and processing.
        capture_delay = rand[0] % 5
        fraction = int.from_bytes(rand[1:5], "big") / 2**32
        bucket = rand[5] % 20
        start, end = (
            (0, 15)
            if bucket < 13
            else (60, 1440)
            if bucket < 17
            else (1440, 2880)
            if bucket < 19
            else (2880, 7200)
        )
        wait = int(start + (end - start) * fraction)
        captured = ctx.last_message.astimezone(dt.UTC) + dt.timedelta(
            minutes=capture_delay
        )
        imported = captured + dt.timedelta(minutes=wait)
        values.update(
            captured_at=captured.isoformat(), imported_at=imported.isoformat()
        )
    elif mode == "immediate":
        values.update(
            captured_at=ctx.last_message.isoformat(),
            imported_at=ctx.last_message.isoformat(),
        )
    if captured_at is not None:
        values["captured_at"] = captured_at
        if imported_at is None and "imported_at" not in row:
            values["imported_at"] = captured_at
    if imported_at is not None:
        values["imported_at"] = imported_at
    return {**row, **context_for({**row, **values}).as_dict()}
