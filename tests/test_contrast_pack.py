from collections import Counter

import pytest

import contrast_pack as cp
import time_anchors as anchors


def tasks(row):
    return {
        (item["task"], item["date"], item["time"]) for item in row["schedule"]
    }


@pytest.mark.parametrize("split,n", [("train", 24), ("eval", 6)])
def test_families(split, n):
    keys = set()
    groups = Counter()
    for i in range(n):
        cases = {m: cp.build(split, i, m) for m in cp.MODES}
        for key, (row, meta) in cases.items():
            signature = anchors.group_id(row)
            assert signature not in keys
            keys.add(signature)
            assert meta["scenario"] == key
            assert meta["family"] == i
            assert (
                anchors.context_for(row).imported_at
                == anchors.context_for(row).captured_at
            )
            assert len(anchors.project(row)["items"]) == len(row["schedule"])
            groups[len(row["schedule"])] += 1
            for s, check in zip(row["schedule"], meta["checks"], strict=True):
                cite = check["evidence"][0]
                msg = row["messages"][cite["message_index"] - 1]
                assert msg["speaker"] == row["participants"][0]
                assert msg["text"] == cite["quote"]
                assert s["task"] in msg["text"] and s["time"] in msg["text"]
            for blocked in meta["blocked"]:
                assert all(
                    (s["task"], s["time"])
                    != (blocked["title"], blocked["time"])
                    for s in row["schedule"]
                )
        for key, other in [
            ("single", "cancelled"),
            ("two", "cancel_first"),
            ("two", "cancel_second"),
            ("two", "reschedule"),
            ("two", "three"),
        ]:
            a, b = cases[key][0], cases[other][0]
            assert a["participants"] == b["participants"]
            assert [
                idx
                for idx, (x, y) in enumerate(
                    zip(a["messages"], b["messages"], strict=True)
                )
                if x != y
            ] == [6]
        original = tasks(cases["two"][0])
        a, b = tasks(cases["cancel_first"][0]), tasks(cases["cancel_second"][0])
        assert not a & b and a | b == original
        assert original < tasks(cases["three"][0])
        updated = tasks(cases["reschedule"][0])
        assert len(original & updated) == 1
        assert {x[:2] for x in original} == {x[:2] for x in updated}
    assert groups == Counter({0: n, 1: 3 * n, 2: 2 * n, 3: n})


def test_partitions_and_scenario_names():
    def objects(pool):
        return {s.split("|")[-1] for s in pool}

    assert not objects(cp.FRESH) & objects(cp.sp.TRAIN + cp.sp.HELD + cp.EXTRA)
    with pytest.raises(ValueError):
        cp.build("eval", 0, "unknown")
