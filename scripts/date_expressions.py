"""Resolve explicit, relative, and weekday Chinese date expressions."""

from __future__ import annotations

import datetime
import re
from typing import Literal

DateStyle = Literal["absolute", "relative", "weekday"]

# 40% absolute, 30% relative, 30% weekday over every 10 generated items.
DATE_STYLE_PATTERN: tuple[DateStyle, ...] = (
    "absolute",
    "relative",
    "absolute",
    "weekday",
    "relative",
    "absolute",
    "weekday",
    "relative",
    "absolute",
    "weekday",
)

WEEKDAY_MAP: dict[str, int] = {
    "一": 0,
    "二": 1,
    "三": 2,
    "四": 3,
    "五": 4,
    "六": 5,
    "日": 6,
    "天": 6,
}

RELATIVE_OFFSETS: dict[str, int] = {
    "今天": 0,
    "明天": 1,
    "后天": 2,
    "大后天": 3,
}

EXPLICIT_DATE_RE = re.compile(
    r"(?:(\d{4})-(\d{1,2})-(\d{1,2}))"
    r"|(?:(\d{4})年(\d{1,2})月(\d{1,2})[日号])"
    r"|(?:(\d{1,2})月(\d{1,2})[日号])"
)
RELATIVE_DAY_RE = re.compile(r"(?<![明前昨])(?:大后天|后天|明天|今天)")
WEEKDAY_RE = re.compile(r"(上|下|本|这)?(?:周|星期|礼拜)([一二三四五六日天])")

DATE_CONVERSION_RULES = """日期换算规则（以对应消息的 date 字段 d 为基准）：
- 今天 / 明天 / 后天 / 大后天 -> d + 0 / 1 / 2 / 3 天；
- 周X / 星期X / 礼拜X -> d 之后最近一个周X（不含当天）；若消息当天就是周X，直接写“周X”有歧义，禁止使用；
- 本周X / 这周X -> 所在自然周（周一开始）内晚于 d 的周X；
- 下周X / 下星期X / 下礼拜X -> 下一个自然周（周一开始）的周X；
- M月D日 / M月D号 -> 不早于 d 的最近一个有效 M月D日（支持跨年）。"""


def choose_date_style(sequence: int) -> DateStyle:
    """Select absolute, relative, or weekday date phrasing in a 40/30/30 mix."""
    return DATE_STYLE_PATTERN[(sequence - 1) % len(DATE_STYLE_PATTERN)]


def date_style_instruction(style: DateStyle) -> str:
    """Return prompt guidance for expressing the scheduled date in chat."""
    if style == "absolute":
        return "日期表达风格（absolute）：绿色气泡使用具体月日写出约定日期（如“9月21日”“12月5号”）。"
    if style == "relative":
        return (
            "日期表达风格（relative）：绿色气泡使用相对日期写出约定日期"
            "（如“今天”“明天”“后天”“大后天”），并与消息日期严格对应。"
        )
    return (
        "日期表达风格（weekday）：绿色气泡使用星期写出约定日期"
        "（如“周三”“本周五”“下周一”）；若消息当天就是周X，禁止直接说“周X”，"
        "下个自然周（周一开始）必须写“下周X”。"
    )


def _nearest_month_day(
    month: int, day: int, base_date: datetime.date
) -> datetime.date | None:
    """Return the nearest valid month/day on or after base_date."""
    if not 1 <= month <= 12 or not 1 <= day <= 31:
        return None
    for year in range(base_date.year, base_date.year + 9):
        try:
            candidate = datetime.date(year, month, day)
        except ValueError:
            continue
        if candidate >= base_date:
            return candidate
    return None


def resolve_date_mentions(
    text: str, base_date: datetime.date
) -> set[datetime.date]:
    """Parse explicit, relative, and weekday date mentions against base_date.

    Ambiguous same-day bare weekdays (for example saying "周日" on a Sunday)
    and past-week phrases ("上周一") are intentionally excluded.
    """
    resolved: set[datetime.date] = set()

    for match in EXPLICIT_DATE_RE.finditer(text):
        iso_y, iso_m, iso_d, cn_y, cn_m, cn_d, short_m, short_d = match.groups()
        if iso_y is not None:
            try:
                resolved.add(datetime.date(int(iso_y), int(iso_m), int(iso_d)))
            except ValueError:
                continue
        elif cn_y is not None:
            try:
                resolved.add(datetime.date(int(cn_y), int(cn_m), int(cn_d)))
            except ValueError:
                continue
        elif short_m is not None and short_d is not None:
            candidate = _nearest_month_day(
                int(short_m), int(short_d), base_date
            )
            if candidate is not None:
                resolved.add(candidate)

    for match in RELATIVE_DAY_RE.finditer(text):
        offset = RELATIVE_OFFSETS[match.group(0)]
        resolved.add(base_date + datetime.timedelta(days=offset))

    for match in WEEKDAY_RE.finditer(text):
        prefix, weekday_char = match.groups()
        target = WEEKDAY_MAP[weekday_char]
        if prefix == "上":
            continue
        if prefix == "下":
            next_monday = base_date + datetime.timedelta(
                days=7 - base_date.weekday()
            )
            resolved.add(next_monday + datetime.timedelta(days=target))
        elif prefix in ("本", "这"):
            this_monday = base_date - datetime.timedelta(
                days=base_date.weekday()
            )
            candidate = this_monday + datetime.timedelta(days=target)
            if candidate > base_date:
                resolved.add(candidate)
        else:
            if target == base_date.weekday():
                continue
            delta = (target - base_date.weekday()) % 7
            resolved.add(base_date + datetime.timedelta(days=delta))

    return resolved
