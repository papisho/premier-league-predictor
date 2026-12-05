"""Fetch Premier League headlines for the website right-hand column.

Tries the official Premier League news listing first. If that page is blocked or is a
JS shell with no article markup (common), falls back to the BBC Premier League RSS feed.
Either way we store title / summary / link / image / published time — not full articles —
into ``site/news.json`` so Streamlit Cloud never scrapes at request time.
"""
from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path
from typing import Any

import requests

from plpred.config import HTTP_HEADERS, SITE_DIR

log = logging.getLogger(__name__)

PL_NEWS_URL = "https://www.premierleague.com/en/news/"
BBC_PL_RSS = "https://feeds.bbci.co.uk/sport/football/premier-league/rss.xml"
MAX_ITEMS = 8
TIMEOUT = 30


def _now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", unescape(text)).strip()


def _clean_item(item: dict[str, Any]) -> dict[str, Any] | None:
    title = _strip_html(str(item.get("title") or ""))
    link = str(item.get("link") or "").strip()
    if not title or not link:
        return None
    summary = _strip_html(str(item.get("summary") or ""))[:280]
    image = str(item.get("image") or "").strip() or None
    published = str(item.get("published") or "").strip() or None
    return {
        "title": title,
        "summary": summary,
        "link": link,
        "image": image,
        "published": published,
    }


def _parse_pl_html(html: str) -> list[dict[str, Any]]:
    """Best-effort parse of premierleague.com/en/news HTML.

    The site is usually a client-rendered shell, so this often returns nothing — callers
    should fall back to BBC RSS.
    """
    items: list[dict[str, Any]] = []
    seen: set[str] = set()

    # Absolute or relative article URLs with a nearby title-ish attribute / heading.
    patterns = [
        re.compile(
            r'<a[^>]+href="(?P<link>https://www\.premierleague\.com/en/news/[^"]+|(/en/news/[^"]+))"[^>]*>'
            r'(?P<body>.*?)</a>',
            re.I | re.S,
        ),
        re.compile(
            r'href="(?P<link>/news/[^"]+)"[^>]*(?:title|aria-label)="(?P<title>[^"]+)"',
            re.I,
        ),
    ]
    for pat in patterns:
        for m in pat.finditer(html):
            link = m.group("link")
            if link.startswith("/"):
                link = "https://www.premierleague.com" + link
            if "/en/news/" == link.rstrip("/") or link.rstrip("/").endswith("/en/news"):
                continue
            title = m.groupdict().get("title") or ""
            body = m.groupdict().get("body") or ""
            if not title:
                heading = re.search(r"<h[1-6][^>]*>(.*?)</h[1-6]>", body, re.I | re.S)
                title = _strip_html(heading.group(1) if heading else body)
            img = None
            im = re.search(r'<img[^>]+src="([^"]+)"', body, re.I)
            if im:
                img = im.group(1)
                if img.startswith("//"):
                    img = "https:" + img
                elif img.startswith("/"):
                    img = "https://www.premierleague.com" + img
            cleaned = _clean_item({"title": title, "link": link, "summary": "", "image": img})
            if cleaned and cleaned["link"] not in seen:
                seen.add(cleaned["link"])
                items.append(cleaned)
            if len(items) >= MAX_ITEMS:
                return items
    return items


def fetch_premier_league(session: requests.Session | None = None) -> list[dict[str, Any]]:
    sess = session or requests.Session()
    headers = {**HTTP_HEADERS, "Accept": "text/html,application/xhtml+xml"}
    resp = sess.get(PL_NEWS_URL, headers=headers, timeout=TIMEOUT)
    resp.raise_for_status()
    items = _parse_pl_html(resp.text)
    if not items:
        raise ValueError("Premier League news page returned no parseable articles")
    return items


def fetch_bbc_rss(session: requests.Session | None = None) -> list[dict[str, Any]]:
    sess = session or requests.Session()
    resp = sess.get(BBC_PL_RSS, headers=HTTP_HEADERS, timeout=TIMEOUT)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    items: list[dict[str, Any]] = []
    for node in root.findall("./channel/item"):
        title = (node.findtext("title") or "").strip()
        link = (node.findtext("link") or "").strip()
        # Drop BBC tracking query params for a cleaner outbound URL.
        link = re.sub(r"\?.*$", "", link)
        summary = (node.findtext("description") or "").strip()
        pub_raw = (node.findtext("pubDate") or "").strip()
        published = None
        if pub_raw:
            try:
                published = parsedate_to_datetime(pub_raw).astimezone(timezone.utc).replace(
                    microsecond=0
                ).isoformat().replace("+00:00", "Z")
            except (TypeError, ValueError, IndexError):
                published = pub_raw
        image = None
        for child in node:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag in ("thumbnail", "content") and child.attrib.get("url"):
                image = child.attrib["url"]
                break
        cleaned = _clean_item({
            "title": title, "link": link, "summary": summary, "image": image, "published": published,
        })
        if cleaned:
            items.append(cleaned)
        if len(items) >= MAX_ITEMS:
            break
    if not items:
        raise ValueError("BBC Premier League RSS returned no items")
    return items


def fetch_news() -> dict[str, Any]:
    """Return a news payload with ``source`` and ``items``. Prefers PL, falls back to BBC."""
    sess = requests.Session()
    try:
        items = fetch_premier_league(sess)
        source = "premierleague.com"
        log.info("Fetched %d Premier League headlines", len(items))
    except Exception as exc:  # noqa: BLE001 — any scrape failure must not break publish
        log.warning("Premier League news unavailable (%s); falling back to BBC RSS", type(exc).__name__)
        try:
            items = fetch_bbc_rss(sess)
            source = "bbc_sport_rss"
            log.info("Fetched %d BBC Premier League headlines", len(items))
        except Exception as bbc_exc:  # noqa: BLE001
            log.warning("BBC RSS also failed (%s)", type(bbc_exc).__name__)
            return {
                "fetched_at": _now_utc(),
                "source": "none",
                "items": [],
                "error": f"{type(exc).__name__}; {type(bbc_exc).__name__}",
            }
    return {"fetched_at": _now_utc(), "source": source, "items": items}


def write_news(path: Path | None = None) -> Path:
    """Fetch headlines and write ``site/news.json``. Always writes a file (possibly empty items)."""
    out = path or (SITE_DIR / "news.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = fetch_news()
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
