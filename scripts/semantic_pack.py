"""Build a deterministic, offline supplement with separate semantic references."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import dataset_generation as gen
import organize_all_datasets as organize
import rebuild_time_dataset as rebuild
import time_anchors as ta
import wechat_screenshot
from export_llamafactory_dataset import atomic_json_write

# Each domain stays in one partition. The alternate verb is never an SFT label.
TRAIN = """
取回|取走|修好的手表
归还|还回|图书馆的画册
领取|去领|门禁卡
提交|递交|报销单
送回|送还|借来的投影仪
寄出|邮寄|签好的合同
购买|买|两包打印纸
取回|拿回|干洗的大衣
送去|送交|比赛报名表
归还|还回|备用钥匙
领取|去领|停车证
取回|拿回|装裱好的照片
寄出|邮寄|三件样品
更换|换掉|饮水机滤芯
归还|还回|折叠推车
取回|拿回|修好的相机
领取|去领|志愿者马甲
提交|上交|参赛名单
购买|买|四节五号电池
寄出|邮寄|展览邀请函
领取|去领|演出票
取回|拿回|改好的窗帘
归还|还回|充电宝
提交|递交|借用申请表
""".strip().splitlines()
HELD = """
归还|还回|露营帐篷
取回|拿回|修好的小提琴
提交|递交|入园申请
领取|去领|体检报告
寄出|邮寄|两份明信片
购买|买|三盒网球
更换|换掉|厨房灯泡
取回|拿回|定做的印章
归还|还回|蓝牙音箱
领取|去领|参会证
提交|上交|设计初稿
寄出|邮寄|毕业纪念册
""".strip().splitlines()
CASES = (
    "single",
    "two",
    "three",
    "cancelled",
    "cancel_one",
    "reschedule",
    "other",
    "shared",
)
NAMES = "田宁 周琪 孙蕾 陈昊 方然 吴梅 赵佳 林悦 叶楠 唐雪 李鹏 齐安".split()


def build_case(split: str, index: int, seed: int = 42) -> tuple[dict, dict]:
    """Construct a dialogue, final commitments, and non-training evidence."""
    if split not in ("train", "eval"):
        raise ValueError("Unknown partition")
    test = split == "eval"
    rng = random.Random(f"{split}/{seed}/{index}")
    kind = CASES[index % len(CASES)]
    first, second, third = rng.sample(HELD if test else TRAIN, 3)
    texts = [f.split("|") for f in (first, second, third)]
    tasks = [v + o for v, _, o in texts]
    me, peer = rng.sample(NAMES, 2)
    date = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randrange(360))
    day = date + dt.timedelta(days=1)
    start = dt.datetime.combine(
        date, dt.time(rng.randrange(8, 21), rng.randrange(40))
    )
    slots = [
        f"{rng.choice(h):02}:{rng.choice(('00', '15', '30', '45'))}"
        for h in [(8, 9, 10), (12, 13, 14), (16, 17, 18), (19, 20)]
    ]
    if index // 8 % 2:
        slots[0], slots[1] = slots[1], slots[0]
    lines = []
    commits = {}

    def say(person, text):
        lines.append(
            dict(
                speaker=person,
                text=text,
                time=(start + dt.timedelta(minutes=len(lines))).strftime(
                    "%Y-%m-%d %H:%M"
                ),
            )
        )
        return len(lines)

    def accept(j, s, change=False):
        absolute = f"{day.month}月{day.day}日"
        tomorrow = rng.choice(["明天", absolute])
        if change:
            line = (
                ("刚改了，我改到" if test else "时间改了，我改成")
                + tomorrow
                + slots[s]
                + tasks[j]
            )
        elif test:
            line = rng.choice(
                [
                    f"{tasks[j]}这事，我定在{tomorrow}{slots[s]}。",
                    f"我把{tasks[j]}排在{tomorrow}{slots[s]}了。",
                ]
            )
        else:
            line = rng.choice(
                [
                    f"我{tomorrow}{slots[s]}{tasks[j]}。",
                    f"{tomorrow}{slots[s]}我去{tasks[j]}。",
                    f"{tasks[j]}，我安排在{tomorrow}{slots[s]}。",
                ]
            )
        commits[j] = (s, say(me, line))

    say(
        peer,
        rng.choice(["明天日程你排好了吗？", "明天还忙得过来吗？"])
        if test
        else rng.choice(
            ["明天怎么安排？", "刚看了下明天的事。", "明天的事得对一下。"]
        ),
    )
    say(me, rng.choice(["我翻一下日历。", "我刚好在排时间。", "我这边有空。"]))
    if kind == "other":
        say(peer, f"我明天{slots[0]}去{tasks[0]}。")
    else:
        accept(0, 0)
    say(
        peer,
        rng.choice(["你下午有空吗？", "路上时间留够了吗？", "还有别的安排吗？"])
        if kind != "other"
        else "这趟不用你跑。",
    )
    if kind in ("two", "three", "cancel_one", "reschedule"):
        accept(1, 1)
    elif kind == "shared":
        say(peer, f"另外我明天{slots[1]}{tasks[1]}。")
    else:
        say(me, rng.choice(["嗯，我知道了。", "好，我看到了。", "我正在看。"]))
    say(
        peer,
        rng.choice(
            ["我刚问过那边了。", "手机刚收到消息。", "那边刚给了回复。"]
        ),
    )
    blocked = []
    if kind in ("cancelled", "cancel_one"):
        which = 1 if kind == "cancel_one" and index // 8 % 2 else 0
        s, _ = commits.pop(which)
        idx = say(
            me,
            f"{tasks[which]}这件我不去了，取消吧。"
            if test
            else f"那我取消{tasks[which]}的安排。",
        )
        blocked.append(
            dict(
                title=tasks[which],
                time=slots[s],
                reason="cancelled",
                message_index=idx,
            )
        )
    elif kind == "reschedule":
        accept(0, 3, True)
        blocked.append(
            dict(
                title=tasks[0],
                time=slots[0],
                reason="superseded",
                message_index=len(lines),
            )
        )
    elif kind == "three":
        accept(2, 2)
    elif kind in ("shared", "other"):
        j = 0 if kind == "other" else 1
        idx = say(
            me,
            f"{tasks[j]}是你去，我不用去。"
            if test
            else f"{tasks[j]}就交给你了，我不去。",
        )
        blocked.append(
            dict(
                title=tasks[j], time=slots[j], reason="other", message_index=idx
            )
        )
    else:
        say(
            me,
            rng.choice(
                [
                    "好，那我按原来的时间去。",
                    "还是原来的安排。",
                    "那时间就不变了。",
                ]
            ),
        )
    say(
        peer,
        rng.choice(["收到，我这边同步好了。", "行，我知道了。", "那就这样。"]),
    )
    say(me, rng.choice(["好的，回头聊。", "嗯，先这样。", "我先忙去了。"]))
    say(peer, rng.choice(["好嘞。", "行，回见。", "好，回头聊。"]))
    schedule = []
    checks = []
    for j, (s, idx) in sorted(commits.items(), key=lambda x: slots[x[1][0]]):
        verb, alt, obj = texts[j]
        schedule.append(
            dict(date=day.isoformat(), owner=me, task=tasks[j], time=slots[s])
        )
        checks.append(
            dict(
                required_facts={
                    "action": verb,
                    "object": obj,
                    "owner": "self",
                    "status": "active",
                },
                accepted_titles=[alt + obj],
                evidence=[
                    {"message_index": idx, "quote": lines[idx - 1]["text"]}
                ],
            )
        )
    cid = f"sem_{split}_{seed}_{index:04d}"
    row = ta.stamp(
        dict(
            conversation_id=cid,
            messages=lines,
            participants=[me, peer],
            schedule=schedule,
            topic="日程沟通",
        )
    )
    gen.validate_conversation(row, "private")
    gen.validate_private_training_schedule(row, expected_count=len(schedule))
    return row, dict(scenario=kind, checks=checks, blocked=blocked)


def reference(row: dict, record: dict, meta: dict | None = None) -> dict:
    """Build a reference using no persona, topic or model prediction."""
    prompt = record["messages"][0]["content"]
    clock = json.loads(prompt.split("时间信息 ", 1)[1].splitlines()[0])
    label = json.loads(record["messages"][1]["content"])
    projected, elapsed = ta.separate({**row, **clock})
    if (
        label != projected
        or Path(record["images"][0]).stem != row["conversation_id"]
    ):
        raise ValueError("Source and exported sample disagree")
    owner = re.split(r"[（(]", row["participants"][0])[0].strip()
    participants = {}
    messages = []
    for i, m in enumerate(row["messages"], 1):
        role = (
            "self"
            if m["speaker"] == owner
            else participants.setdefault(
                m["speaker"], f"other{len(participants) + 1}"
            )
        )
        messages.append(dict(index=i, role=role, text=m["text"]))
    if meta is None:
        meta = dict(
            scenario="expired"
            if elapsed and not projected["items"]
            else "legacy",
            checks=[
                dict(accepted_titles=[], evidence=[], required_facts={})
                for _ in projected["items"]
            ],
            blocked=[],
        )
    if len(meta["checks"]) != len(projected["items"]):
        raise ValueError("Reference count mismatch")
    for check in meta["checks"]:
        for cite in check["evidence"]:
            ix = cite["message_index"]
            if (
                not 1 <= ix <= len(messages)
                or messages[ix - 1]["role"] != "self"
                or cite["quote"] != messages[ix - 1]["text"]
            ):
                raise ValueError("Invalid evidence")
    return dict(
        conversation_id=row["conversation_id"],
        imported_at=clock["imported_at"],
        clock=clock,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        target=projected,
        messages=messages,
        **meta,
    )


def dump_lines(file, rows):
    """Write UTF-8 JSONL outside the SFT registry."""
    file.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def legacy_references(base: Path):
    """Export old validation data in its original order with explicit IDs."""
    rows = {
        r["conversation_id"]: r
        for kind in ("private", "group")
        for r in json.loads((base / f"{kind}_conversations.json").read_text())
    }
    parts = json.loads((base / "source_split.json").read_text())["splits"]
    records = json.loads(
        (base / f"{organize.DATASET_NAME}_eval.json").read_text()
    )
    pairs = [
        json.loads(s)
        for s in (base / "clock_pairs_eval.jsonl").read_text().splitlines()
    ]
    for i, r in enumerate(records + pairs):
        cid = Path(r["images"][0]).stem
        if parts[cid] != "eval":
            raise ValueError("Training conversation in validation")
        ta.verify_image(rows[cid], base / r["images"][0])
        j = i - len(records)
        yield dict(
            id=f"main-{i:03}" if j < 0 else f"pair-{j // 2:03}-{j % 2}",
            **reference(rows[cid], r),
        )


def main():
    """Render new images only. Preserve existing data and split membership."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--legacy", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    objects = [
        (part, *build_case(part, i, a.seed))
        for part, n in (("train", 192), ("eval", 48))
        for i in range(n)
    ]
    splits = {r["conversation_id"]: part for part, r, _ in objects}
    rows = [r for _, r, _ in objects]
    details = {r["conversation_id"]: m for _, r, m in objects}
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    images = out / "images"
    images.mkdir()
    font = wechat_screenshot.resolve_font()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(
            pool.map(
                rebuild.render, [(r, images, font) for r in rows], chunksize=4
            )
        )
    for row in rows:
        ta.verify_image(row, images / (row["conversation_id"] + ".png"))
    atomic_json_write(out / "private_conversations.json", rows)
    atomic_json_write(out / "group_conversations.json", [])
    atomic_json_write(
        out / "source_split.json", dict(seed=a.seed, splits=splits)
    )
    organize.build_dataset(
        rows, [], {}, {}, out, seed=a.seed, eval_ratio=0, original_splits=splits
    )
    organize.validate_output(out, len(rows))
    by_id = {r["conversation_id"]: r for r in rows}
    samples = json.loads(
        (out / f"{organize.DATASET_NAME}_eval.json").read_text()
    )
    refs = []
    for i, r in enumerate(samples):
        cid = Path(r["images"][0]).stem
        if splits[cid] != "eval":
            raise ValueError("Split leak")
        refs.append(
            dict(
                id=f"challenge-{i:03}", **reference(by_id[cid], r, details[cid])
            )
        )
    dump_lines(out / "semantic_eval.jsonl", refs)
    if a.legacy:
        dump_lines(out / "legacy_eval.jsonl", legacy_references(a.legacy))
    print(Counter(splits.values()), Counter(x["scenario"] for x in refs))


if __name__ == "__main__":
    main()
