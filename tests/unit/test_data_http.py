"""Unit tests for svo.data's HTTP range reader: retry/backoff and Content-Range parsing.
Mocks urllib so no network is used."""
import urllib.error

import pytest

dat = pytest.importorskip("svo.data")


class FakeResponse:
    def __init__(self, body, status=206, content_range=None):
        self.body = body
        self.status = status
        self.headers = {"Content-Range": content_range} if content_range else {}

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_ranged_get_parses_content_range(monkeypatch):
    def fake_urlopen(req, timeout=None):
        assert req.headers["Range"] == "bytes=5-9"
        return FakeResponse(b"hello", content_range="bytes 5-9/100")

    monkeypatch.setattr(dat.urllib.request, "urlopen", fake_urlopen)
    data, total = dat._ranged_get("http://x", 5, 5)
    assert data == b"hello"
    assert total == 100


def test_ranged_get_retry_recovers_from_transient_failures(monkeypatch):
    calls = {"n": 0}

    def flaky_urlopen(req, timeout=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.URLError("transient")
        return FakeResponse(b"ok", content_range="bytes 0-1/2")

    monkeypatch.setattr(dat.urllib.request, "urlopen", flaky_urlopen)
    monkeypatch.setattr(dat.time, "sleep", lambda s: None)
    data, total = dat._ranged_get_retry("http://x", 0, 2, retries=5)
    assert data == b"ok" and total == 2
    assert calls["n"] == 3


def test_ranged_get_retry_gives_up_after_max_attempts(monkeypatch):
    def always_fails(req, timeout=None):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(dat.urllib.request, "urlopen", always_fails)
    monkeypatch.setattr(dat.time, "sleep", lambda s: None)
    with pytest.raises(urllib.error.URLError):
        dat._ranged_get_retry("http://x", 0, 2, retries=3)


def test_ranged_get_rejects_unhonoured_range(monkeypatch):
    def ignores_range(req, timeout=None):
        return FakeResponse(b"whole file", status=200, content_range=None)

    monkeypatch.setattr(dat.urllib.request, "urlopen", ignores_range)
    with pytest.raises(RuntimeError):
        dat._ranged_get("http://x", 10, 5)
