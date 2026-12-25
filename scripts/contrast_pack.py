"""Render minimally different training dialogues for confirmation and cancellation."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import semantic_pack as sp
import time_anchors as ta
from export_llamafactory_dataset import atomic_json_write

FRESH = """归还|送还|卷尺
寄出|邮寄|两份校样
领取|去领|手工课材料
购买|买|三筒羽毛球
更换|换掉|相机背带
取回|拿回|修好的闹钟
提交|递交|场地申请
归还|还回|会议室话筒
送回|送还|外借的手推车
领取|去领|体测号码牌
取回|拿回|修好的自行车
送去|送交|作品登记表""".splitlines()
EXTRA = """更换|换掉|门铃电池
归还|还回|排球
提交|递交|转岗申请
取回|拿回|修好的背包
购买|买|两盒粉笔
领取|去领|图书卡
寄出|邮寄|两张样片
购买|买|三桶油漆
提交|递交|志愿者名单
归还|还回|活动室钥匙
取回|拿回|修好的台灯
领取|去领|工作服""".splitlines()
MODES = (
    "single",
    "cancelled",
    "two",
    "cancel_first",
    "cancel_second",
    "reschedule",
    "three",
)


def build(split: str, family: int, mode: str, seed: int = 429):
    """Keep the same conversation prefix, changing the final decision only."""
    if split not in ("train", "eval") or mode not in MODES:
        raise ValueError("Unknown case")
    test = split == "eval"
    rng = random.Random(f"{seed}/{split}/{family}")
    catalog = FRESH if test else sp.TRAIN + EXTRA
    me, peer = rng.sample(sp.NAMES, 2)
    terms = [item.split("|") for item in rng.sample(catalog, 3)]
    titles = [x[0] + x[2] for x in terms]
    date = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randrange(360))
    start = dt.datetime.combine(
        date, dt.time(rng.randrange(6, 9), rng.randrange(41))
    )
    days = [
        date + dt.timedelta(days=d)
        for d in rng.choice([(1, 1, 1), (0, 0, 1), (1, 2, 2), (1, 1, 2)])
    ]
    slots = [
        f"{rng.choice(h):02}:{rng.choice(('00', '15', '20', '30', '45'))}"
        for h in [(10, 11), (13, 14), (16, 17), (18, 19, 20)]
    ]
    if family % 3 == 1:
        slots[0], slots[1] = slots[1], slots[0]

    def date_text(day):
        relative = ("今天", "明天", "后天")[(day - date).days]
        return rng.choice([relative, f"{day.month}月{day.day}日"])

    def plan(idx):
        t = date_text(days[idx]) + slots[idx]
        action = titles[idx]
        forms = (
            [f"{action}我选{t}去。", f"{t}轮到我去{action}了。"]
            if test
            else [
                f"我定在{t}{action}。",
                f"我把{action}放在{t}了。",
                f"{action}这件事，定在{t}。",
                f"{t}我去{action}。",
                f"{action}的话，我就{t}过去。",
            ]
        )
        return rng.choice(forms)

    a, b, c = [plan(i) for i in range(3)]
    only = mode in ("single", "cancelled")
    rows = [
        (
            peer,
            rng.choice(
                [
                    "这两天的安排确定了吗？",
                    "最近事情挺多吧？",
                    "事情排得过来吗？",
                ]
            ),
        ),
        (
            me,
            rng.choice(
                [
                    "我正好在看日历。",
                    "时间都留出来了。",
                    "我把要跑的地方理了理。",
                ]
            ),
        ),
        (me, a),
        (
            peer,
            rng.choice(["还要跑别的地方吗？", "后面还有事吗？", "就这件吗？"]),
        ),
        (me, "剩下的事有人管了。" if only else b),
        (
            peer,
            rng.choice(
                ["我刚问了下那边。", "你再确认一下吧。", "那边回消息了。"]
            ),
        ),
    ]
    shifted = days[0]
    later = date_text(shifted) + slots[3]
    remove0 = (
        f"{titles[0]}不用我去了。"
        if test
        else rng.choice(
            [
                f"我取消{titles[0]}了。",
                f"{titles[0]}那件事不去了，取消。",
                f"{titles[0]}不用去了，已经取消。",
            ]
        )
    )
    remove1 = (
        f"{titles[1]}不用我去了。"
        if test
        else rng.choice(
            [f"取消{titles[1]}，别的不变。", f"{titles[1]}不用再去了，取消吧。"]
        )
    )
    final = {
        "single": rng.choice(
            ["照原计划，我会去。", "我还是按约好的时间去。", "好，还是我去办。"]
        ),
        "cancelled": remove0,
        "two": rng.choice(
            [
                "两件我都去，时间没动。",
                "我还是按原计划去办。",
                "对过了，不用调整。",
            ]
        ),
        "cancel_first": remove0,
        "cancel_second": remove1,
        "reschedule": f"{titles[0]}挪到{later}了。"
        if test
        else rng.choice(
            [
                f"我改成{later}{titles[0]}。",
                f"{titles[0]}改到{later}，其他不变。",
            ]
        ),
        "three": c,
    }[mode]
    rows.extend(
        [
            (me, final),
            (peer, rng.choice(["好的，知道了。", "那就这么定。"])),
            (me, rng.choice(["行，回头聊。", "嗯，我记下了。"])),
            (peer, "好，回见。"),
        ]
    )
    messages = [
        dict(
            speaker=x,
            text=y,
            time=(start + dt.timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M"),
        )
        for i, (x, y) in enumerate(rows)
    ]
    active = {
        "single": [0],
        "cancelled": [],
        "two": [0, 1],
        "cancel_first": [1],
        "cancel_second": [0],
        "reschedule": [0, 1],
        "three": [0, 1, 2],
    }[mode]
    old = slots[0]
    if mode == "reschedule":
        slots[0] = slots[3]
    checks = []
    sched = []
    for j in sorted(active, key=lambda j: (days[j], slots[j])):
        ix = 7 if mode == "reschedule" and j == 0 else (3, 5, 7)[j]
        sched.append(
            dict(date=str(days[j]), owner=me, task=titles[j], time=slots[j])
        )
        checks.append(
            dict(
                required_facts=dict(
                    action=terms[j][0],
                    object=terms[j][2],
                    owner="self",
                    status="active",
                ),
                accepted_titles=[terms[j][1] + terms[j][2]],
                evidence=[
                    dict(message_index=ix, quote=messages[ix - 1]["text"])
                ],
            )
        )
    blocked = []
    if mode in ("cancelled", "cancel_first", "cancel_second", "reschedule"):
        idx = int(mode == "cancel_second")
        blocked.append(
            dict(
                title=titles[idx],
                time=slots[1] if idx else old,
                reason="superseded" if mode == "reschedule" else "cancelled",
                message_index=7,
            )
        )
    cid = f"contrast_{split}_{seed}_{family:02}_{MODES.index(mode)}"
    row = ta.stamp(
        dict(
            conversation_id=cid,
            messages=messages,
            participants=[me, peer],
            schedule=sched,
            topic="近期安排",
        )
    )
    sp.gen.validate_conversation(row, "private")
    sp.gen.validate_private_training_schedule(row, expected_count=len(sched))
    return row, dict(
        family=family, scenario=mode, checks=checks, blocked=blocked
    )


def main():
    """Generate a new directory. Keep entire families in one partition."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=429)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    collection = [
        (s, *build(s, i, m, a.seed))
        for s, n in (("train", 24), ("eval", 6))
        for i in range(n)
        for m in MODES
    ]
    rows = [row for _, row, _ in collection]
    lookup = {r["conversation_id"]: (r, meta) for _, r, meta in collection}
    parts = {r["conversation_id"]: s for s, r, _ in collection}
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    images = out / "images"
    images.mkdir()
    font = sp.wechat_screenshot.resolve_font()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(
            pool.map(
                sp.rebuild.render,
                [(r, images, font) for r in rows],
                chunksize=3,
            )
        )
    for row in rows:
        ta.verify_image(row, images / (row["conversation_id"] + ".png"))
    atomic_json_write(out / "private_conversations.json", rows)
    atomic_json_write(out / "group_conversations.json", [])
    atomic_json_write(
        out / "source_split.json", dict(seed=a.seed, splits=parts)
    )
    sp.organize.build_dataset(
        rows, [], {}, {}, out, seed=a.seed, eval_ratio=0, original_splits=parts
    )
    sp.organize.validate_output(out, len(rows))
    references = []
    for i, r in enumerate(
        json.loads((out / f"{sp.organize.DATASET_NAME}_eval.json").read_text())
    ):
        cid = Path(r["images"][0]).stem
        if parts[cid] != "eval":
            raise ValueError("split mismatch")
        src, meta = lookup[cid]
        references.append(
            dict(id=f"challenge-{i:03}", **sp.reference(src, r, meta))
        )
    sp.dump_lines(out / "semantic_eval.jsonl", references)
    print("Generated", len(rows), "held out", len(references))


if __name__ == "__main__":
    main()
