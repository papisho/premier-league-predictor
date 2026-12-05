"""News ingest: PL HTML parse + BBC RSS fallback."""
from __future__ import annotations

from plpred.ingest import news


BBC_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:media="http://search.yahoo.com/mrss/">
  <channel>
    <title>BBC Sport</title>
    <item>
      <title>Sample PL headline</title>
      <link>https://www.bbc.co.uk/sport/football/articles/abc?at_medium=RSS</link>
      <description>A short summary.</description>
      <pubDate>Fri, 04 Dec 2026 15:14:51 GMT</pubDate>
      <media:thumbnail width="240" height="135" url="https://example.com/thumb.jpg"/>
    </item>
  </channel>
</rss>
"""

PL_SAMPLE = """
<html><body>
  <a href="/en/news/12345-example-story">
    <img src="/content/img.jpg"/>
    <h3>Official PL story</h3>
  </a>
</body></html>
"""


def test_parse_pl_html_extracts_article():
    items = news._parse_pl_html(PL_SAMPLE)
    assert len(items) == 1
    assert items[0]["title"] == "Official PL story"
    assert items[0]["link"].endswith("/en/news/12345-example-story")
    assert items[0]["image"].startswith("https://www.premierleague.com/")


def test_bbc_rss_via_mocked_get(monkeypatch):
    class FakeResp:
        content = BBC_SAMPLE.encode()
        def raise_for_status(self):
            return None

    class FakeSession:
        def get(self, *args, **kwargs):
            return FakeResp()

    items = news.fetch_bbc_rss(FakeSession())
    assert len(items) == 1
    assert items[0]["title"] == "Sample PL headline"
    assert items[0]["link"] == "https://www.bbc.co.uk/sport/football/articles/abc"
    assert items[0]["image"] == "https://example.com/thumb.jpg"
    assert items[0]["published"].startswith("2026-12-04")


def test_fetch_news_falls_back_to_bbc(monkeypatch):
    def boom(*args, **kwargs):
        raise ValueError("blocked")

    monkeypatch.setattr(news, "fetch_premier_league", boom)

    class FakeResp:
        content = BBC_SAMPLE.encode()
        def raise_for_status(self):
            return None

    class FakeSession:
        def get(self, *args, **kwargs):
            return FakeResp()

    monkeypatch.setattr(news.requests, "Session", FakeSession)
    payload = news.fetch_news()
    assert payload["source"] == "bbc_sport_rss"
    assert len(payload["items"]) == 1
