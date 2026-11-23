import datetime
import email.message
import email.utils
import io
import json
import urllib.error
from pathlib import Path
from unittest.mock import Mock

import pytest

import dataset_generation
import export_group_llamafactory_dataset as group_export
import export_llamafactory_dataset as private_export


def _http_error(
    code: int,
    *,
    headers: dict[str, str] | None = None,
    body: str = "rate limit",
) -> urllib.error.HTTPError:
    message = email.message.Message()
    for key, value in (headers or {}).items():
        message[key] = value
    return urllib.error.HTTPError(
        "https://example.test/v1/chat/completions",
        code,
        "Error",
        message,
        io.BytesIO(body.encode("utf-8")),
    )


def _ok_response(payload: dict) -> io.BytesIO:
    body = {"choices": [{"message": {"content": json.dumps(payload)}}]}
    return io.BytesIO(json.dumps(body).encode("utf-8"))


def _client(attempts: int = 3) -> dataset_generation.ChatCompletionClient:
    return dataset_generation.ChatCompletionClient(
        api_key="test-key",
        api_url="https://example.test/v1/chat/completions",
        model="test-model",
        provider_name="TestProvider",
        request_attempts=attempts,
    )


@pytest.mark.parametrize(
    ("code", "header_value", "expected"),
    [
        (429, "7", 7.0),
        (503, "120", 60.0),
        (429, "2.5", 2.5),
    ],
)
def test_complete_honors_and_caps_retry_after(
    monkeypatch, code, header_value, expected
):
    sleeps: list[float] = []
    monkeypatch.setattr(dataset_generation.time, "sleep", sleeps.append)
    calls = 0

    def fake_urlopen(request, *, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _http_error(code, headers={"Retry-After": header_value})
        return _ok_response({"ok": True})

    monkeypatch.setattr(
        dataset_generation.urllib.request, "urlopen", fake_urlopen
    )
    assert _client().complete("sys", "usr", temperature=0.0) == {"ok": True}
    assert sleeps == [expected]


def test_complete_parses_http_date_retry_after(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(dataset_generation.time, "sleep", sleeps.append)
    retry_at = datetime.datetime.now(
        datetime.timezone.utc
    ) + datetime.timedelta(seconds=12)
    header = email.utils.format_datetime(retry_at, usegmt=True)
    calls = 0

    def fake_urlopen(request, *, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _http_error(429, headers={"Retry-After": header})
        return _ok_response({"ok": True})

    monkeypatch.setattr(
        dataset_generation.urllib.request, "urlopen", fake_urlopen
    )
    assert _client().complete("sys", "usr", temperature=0.0) == {"ok": True}
    assert len(sleeps) == 1
    assert 8.0 <= sleeps[0] <= 15.0


def test_complete_uses_exponential_backoff_with_jitter_when_no_retry_after(
    monkeypatch,
):
    sleeps: list[float] = []
    monkeypatch.setattr(dataset_generation.time, "sleep", sleeps.append)
    monkeypatch.setattr(dataset_generation.random, "uniform", lambda a, b: 0.25)

    def fake_urlopen(request, *, timeout):
        raise _http_error(500, headers={"Retry-After": "9"})

    monkeypatch.setattr(
        dataset_generation.urllib.request, "urlopen", fake_urlopen
    )
    with pytest.raises(RuntimeError, match="HTTP 500"):
        _client(attempts=6).complete("sys", "usr", temperature=0.0)
    assert sleeps == [2.25, 4.25, 8.25, 16.25, 30.25]


def test_complete_falls_back_when_retry_after_invalid(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(dataset_generation.time, "sleep", sleeps.append)
    monkeypatch.setattr(dataset_generation.random, "uniform", lambda a, b: 0.5)
    calls = 0

    def fake_urlopen(request, *, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _http_error(429, headers={"Retry-After": "not-a-date"})
        if calls == 2:
            raise _http_error(429, headers={"Retry-After": "-3"})
        return _ok_response({"ok": True})

    monkeypatch.setattr(
        dataset_generation.urllib.request, "urlopen", fake_urlopen
    )
    assert _client(attempts=3).complete("sys", "usr", temperature=0.0) == {
        "ok": True
    }
    assert sleeps == [2.5, 4.5]


def test_complete_does_not_retry_non_retryable_4xx(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(dataset_generation.time, "sleep", sleeps.append)
    urlopen = Mock(side_effect=_http_error(400, body="bad request"))
    monkeypatch.setattr(dataset_generation.urllib.request, "urlopen", urlopen)
    with pytest.raises(RuntimeError, match="HTTP 400"):
        _client(attempts=3).complete("sys", "usr", temperature=0.0)
    assert urlopen.call_count == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("module", "fn_name", "demo"),
    [
        (private_export, "label_conversation", "private_demo.json"),
        (group_export, "label_with_teacher", "group_demo.json"),
    ],
)
def test_teacher_does_not_nested_retry_runtime_error(
    monkeypatch, module, fn_name, demo
):
    sleeps: list[float] = []
    monkeypatch.setattr(module.time, "sleep", sleeps.append)
    conversation = json.loads(
        (Path(__file__).resolve().parents[1] / "examples" / demo).read_text(
            encoding="utf-8"
        )
    )[0]
    client = Mock()
    client.complete.side_effect = RuntimeError("HTTP 429 exhausted")
    label_fn = getattr(module, fn_name)
    with pytest.raises(RuntimeError, match="HTTP 429 exhausted"):
        label_fn(client, conversation)
    assert client.complete.call_count == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("module", "fn_name", "demo"),
    [
        (private_export, "label_conversation", "private_demo.json"),
        (group_export, "label_with_teacher", "group_demo.json"),
    ],
)
def test_teacher_retries_invalid_label_up_to_three_times(
    monkeypatch, module, fn_name, demo
):
    sleeps: list[float] = []
    monkeypatch.setattr(module.time, "sleep", sleeps.append)
    conversation = json.loads(
        (Path(__file__).resolve().parents[1] / "examples" / demo).read_text(
            encoding="utf-8"
        )
    )[0]
    label_fn = getattr(module, fn_name)

    # Succeeds on 3rd attempt after two schema failures.
    valid = {"items": []}
    client = Mock()
    client.complete.side_effect = [{"wrong": 1}, {"items": "bad"}, valid]
    assert label_fn(client, conversation) == valid
    assert client.complete.call_count == 3
    assert sleeps == [0.5, 0.5]

    # Fails after default 3 invalid attempts (no longer 5).
    sleeps.clear()
    client = Mock()
    client.complete.return_value = {"wrong": 1}
    with pytest.raises(RuntimeError, match="连续 3 次"):
        label_fn(client, conversation)
    assert client.complete.call_count == 3
    assert sleeps == [0.5, 0.5]
