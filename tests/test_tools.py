import pytest
import requests

import wikiagent.tools as T


class FakeResp:
    def __init__(self, status, extract="", headers=None):
        self.status_code, self.headers, self._extract = status, headers or {}, extract

    def json(self):
        return {"query": {"pages": {"1": {"extract": self._extract}}}}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error")


@pytest.fixture
def wiki(monkeypatch, tmp_path):
    """Fake Wikipedia: replies with the queued responses in order; records sleeps instead of sleeping."""
    queue, calls, sleeps = [], [], []
    monkeypatch.setattr(T, "TEXT_CACHE_DIR", tmp_path / "wiki_text")
    monkeypatch.setattr(T, "_mem_cache", {})
    monkeypatch.setattr(T.time, "sleep", sleeps.append)

    def fake_get(url, params, headers, timeout):
        calls.append((params["titles"], headers["User-Agent"]))
        return queue.pop(0)

    monkeypatch.setattr(requests, "get", fake_get)
    return queue, calls, sleeps


def test_read_page_retries_on_429_and_caches(wiki, monkeypatch):
    queue, calls, sleeps = wiki
    queue += [FakeResp(429, headers={"Retry-After": "3"}), FakeResp(429), FakeResp(200, "Ferrari is an Italian\n\n\ncarmaker.")]
    assert T.read_page("Ferrari") == "Ferrari is an Italian\ncarmaker."
    assert len(calls) == 3 and "github.com" in calls[0][1]  # identifying User-Agent
    assert 3.0 in sleeps and 4.0 in sleeps  # honored Retry-After, then exponential backoff

    # Second read: served from cache, no request. Also from disk after the memory cache is cleared.
    assert T.read_page("Ferrari").startswith("Ferrari") and len(calls) == 3
    monkeypatch.setattr(T, "_mem_cache", {})
    assert T.read_page("Ferrari", max_chars=7) == "Ferrari..." and len(calls) == 3


def test_read_page_gives_up_after_max_attempts(wiki):
    queue, calls, _ = wiki
    queue += [FakeResp(429)] * T.MAX_ATTEMPTS
    with pytest.raises(requests.HTTPError):
        T.read_page("Italy")
    assert len(calls) == T.MAX_ATTEMPTS
    assert not (T.TEXT_CACHE_DIR / "x").parent.exists() or not any(T.TEXT_CACHE_DIR.iterdir())  # failures not cached


def test_missing_page_is_cached_as_empty(wiki):
    queue, calls, _ = wiki
    queue.append(FakeResp(200, ""))
    assert "No text found" in T.read_page("Nonexistent page")
    assert "No text found" in T.read_page("Nonexistent page") and len(calls) == 1
