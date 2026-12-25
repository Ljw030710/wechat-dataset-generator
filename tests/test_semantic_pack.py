import copy
import json

import pytest

import flash_judge as judge
import semantic_pack as pack
import semantic_score as score
import time_anchors as ta


def sample(i=1):
    row, meta = pack.build_case("eval", i)
    target = ta.project(row)
    r = pack.rebuild.private.build_sft_record(
        "images/" + row["conversation_id"] + ".png", target, conversation=row
    )
    ref = dict(id="challenge-000", **pack.reference(row, r, meta))
    return ref, dict(id=ref["id"], text=json.dumps(target))


def test_coverage_and_no_leakage():
    assert not set(x.split("|")[-1] for x in pack.TRAIN) & set(
        x.split("|")[-1] for x in pack.HELD
    )
    for i in range(8):
        ref, pred = sample(i)
        assert score.score_row(ref, pred)["all_known"]
        assert len(ref["target"]["items"]) == [1, 2, 3, 0, 1, 2, 0, 1][i]
        assert "topic" not in ref
        assert "participants" not in ref


def test_alias_order_and_time():
    ref, pred = sample()
    target = copy.deepcopy(ref["target"])
    a, b = target["items"]
    a["title"] = ref["checks"][0]["accepted_titles"][0]
    target["items"].reverse()
    pred["text"] = json.dumps(target)
    assert score.score_row(ref, pred)["all_known"]
    a["time"], b["time"] = b["time"], a["time"]
    pred["text"] = json.dumps(target)
    result = score.score_row(ref, pred)
    assert result["known_matches"] == 0 and result["needs_review"]
    b.update(a)
    pred["text"] = json.dumps(target)
    assert not score.score_row(ref, pred)["valid"]


def test_empty_is_not_failure_or_success_by_default():
    ref, pred = sample(3)
    for raw in [
        "{}",
        "bad",
        '{"items":[],"items":[]}',
        '{"items":[],"note":"x"}',
    ]:
        pred["text"] = raw
        assert (
            score.summarize([score.score_row(ref, pred)])["empty_correct"] == 0
        )
    pred["text"] = '{"items":[]}'
    r, _ = sample(0)
    assert score.score_row(r, pred)["hard_pass"] is False
    assert score.score_row(ref, pred)["hard_pass"] is True
    with pytest.raises(ValueError):
        score.report({ref["id"]: ref}, {})


def test_judge_evidence_and_alignment():
    ref, pred = sample(0)
    data = judge.payload(ref, json.loads(pred["text"]))
    assert "id" not in data and "conversation_id" not in data
    c = ref["checks"][0]["evidence"][0]
    ok = dict(
        verdict="pass",
        matches=[[0, 0]],
        evidence=[dict(index=c["message_index"], quote=c["quote"])],
        reason="同一动作",
    )
    assert judge.verify(data, ok) == ok
    for patch in [
        dict(verdict=True),
        dict(evidence=[]),
        dict(evidence=[dict(index=2, quote="虚构")]),
        dict(matches=[[0, 0], [0, 0]]),
        dict(matches=[]),
        dict(matches=[[True, 0]]),
    ]:
        with pytest.raises(ValueError):
            judge.verify(data, {**ok, **patch})


def test_incomplete_and_cancelled():
    ref, pred = sample(4)
    y = json.loads(pred["text"])
    y["items"][0]["title"] = ref["blocked"][0]["title"]
    pred["text"] = json.dumps(y)
    assert score.score_row(ref, pred)["blocked_title_hits"] == ["cancelled"]
    assert not score.score_row(ref, pred)["all_known"]
    ref, pred = sample(2)
    y = json.loads(pred["text"])
    y["items"].pop()
    pred["text"] = json.dumps(y)
    assert not score.score_row(ref, pred)["hard_pass"]


def test_flash_cannot_rescue_substitution_or_wrong_time():
    ref, pred = sample(0)
    answer = {
        "status": "verified",
        "answer": {"verdict": "pass", "matches": [[0, 0]]},
    }
    assert score.adjudicate(ref, pred, answer) == "known_title"
    item = json.loads(pred["text"])["items"][0]
    item["title"] = "把吊桶送到楼下"
    pred["text"] = json.dumps({"items": [item]})
    assert score.adjudicate(ref, pred, answer) == "needs_review"
    item["time"] = "23:59"
    pred["text"] = json.dumps({"items": [item]})
    assert score.adjudicate(ref, pred, answer) == "time_error"
    pred["text"] = '{"items":[]}'
    assert score.adjudicate(ref, pred, answer) == "count_error"


def test_flash_cannot_swap_times():
    ref, pred = sample(1)
    answer = {
        "status": "verified",
        "answer": {"verdict": "pass", "matches": [[0, 1], [1, 0]]},
    }
    assert score.adjudicate(ref, pred, answer) == "time_conflict"


def test_repeat_or_stale_evaluation_is_rejected():
    import hashlib

    import semantic_review as review

    ref, pred = sample(0)
    params = ({ref["id"]: ref}, {ref["id"]: pred}, "trial", [ref["id"]])
    jobs = review.prepare(*params)
    assert len(jobs) == 1 and "trial" not in judge.compact(jobs[0]["data"])
    data = jobs[0]["data"]
    digest = hashlib.sha256(
        (judge.MODEL + judge.PROMPT + judge.compact(data)).encode()
    ).hexdigest()
    row = {"status": "reserved", "id": jobs[0]["id"], "input_digest": digest}
    assert (
        list(review.join(*params, [row]))[0]["judge_status"] == "not_evaluated"
    )
    with pytest.raises(ValueError):
        list(review.join(*params, [row, row]))
    with pytest.raises(ValueError):
        list(review.join(*params, [{**row, "input_digest": "changed"}]))
    with pytest.raises(ValueError):
        list(review.join(*params, [{"id": row["id"], "status": "verified"}]))


def test_generation_partition_and_role_evidence():
    seen = set()
    for split, count in [("train", 192), ("eval", 48)]:
        for i in range(count):
            row, meta = pack.build_case(split, i)
            key = ta.group_id(row)
            assert key not in seen
            seen.add(key)
            for check, task in zip(
                meta["checks"], row["schedule"], strict=True
            ):
                cite = check["evidence"][0]
                m = row["messages"][cite["message_index"] - 1]
                assert m["speaker"] == row["participants"][0]
                assert task["task"] in m["text"] and task["time"] in m["text"]
                assert check["accepted_titles"][0] != task["task"]
            for b in meta["blocked"]:
                assert all(
                    (x["task"], x["time"]) != (b["title"], b["time"])
                    for x in row["schedule"]
                )


def test_reference_metadata_isolation():
    row, meta = pack.build_case("eval", 0)
    row["participants"][0] += "（测试人物隐私）"
    row["topic"] = "隐藏大纲"
    r = pack.rebuild.private.build_sft_record(
        "images/" + row["conversation_id"] + ".png",
        ta.project(row),
        conversation=row,
    )
    ref = pack.reference(row, r, meta)
    assert "测试人物隐私" not in str(ref) and "隐藏大纲" not in str(ref)
    assert "accepted_titles" not in str(r)
    assert "required_facts" not in str(r)
    meta["checks"][0]["evidence"][0]["quote"] = "捏造的引文"
    with pytest.raises(ValueError):
        pack.reference(row, r, meta)
