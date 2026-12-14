"""BYOK chat helpers: model-log grounding, optional web snippets, provider HTTP calls."""
from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import quote_plus

import httpx
import pandas as pd

PROVIDERS = ("GPT", "Claude", "Gemini")
_EXTERNAL_RE = re.compile(r"\buse\s+external\b", re.I)


def wants_external(text: str, *, toggle: bool = False) -> bool:
    """True when the user opts into external/web-assisted answers."""
    if toggle:
        return True
    return bool(_EXTERNAL_RE.search(text or ""))


def build_model_context(log: pd.DataFrame, *, max_upcoming: int = 12, max_graded: int = 40) -> str:
    """Compact text context from the public prediction log only."""
    if log is None or log.empty:
        return "MODEL_CONTEXT: (empty prediction log)"

    lines: list[str] = ["MODEL_CONTEXT (frozen public prediction log only):"]
    done = log[log["result"].notna()] if "result" in log.columns else log.iloc[0:0]
    upcoming = log[log["result"].isna()] if "result" in log.columns else log

    lines.append(f"Graded matches: {len(done)}. Upcoming / ungraded: {len(upcoming)}.")
    if not done.empty and "correct" in done.columns:
        lines.append(f"1X2 pick accuracy: {done['correct'].astype(float).mean():.1%} (n={len(done)}).")
        if "rps" in done.columns and done["rps"].notna().any():
            lines.append(f"Mean model RPS: {done['rps'].astype(float).mean():.4f} (lower is better).")
        if "book_rps" in done.columns and done["book_rps"].notna().any():
            lines.append(f"Mean book RPS: {done['book_rps'].astype(float).mean():.4f}.")

    for name, pick_col, correct_col in (
        ("Best", "best_label", "best_correct"),
        ("BTTS", "btts_pick", "btts_correct"),
        ("Goals", "goals_pick", "goals_correct"),
        ("Smart", "smart_label", "smart_correct"),
    ):
        if correct_col not in done.columns:
            continue
        sub = done.dropna(subset=[correct_col])
        if sub.empty:
            lines.append(f"{name} market: no graded picks yet.")
            continue
        hit = float(sub[correct_col].astype(float).mean())
        lines.append(f"{name} market hit rate: {hit:.1%} (n={len(sub)}).")

    if not done.empty:
        lines.append("Recent graded results:")
        cols = [c for c in (
            "kickoff", "gameweek", "home", "away", "pick", "result", "correct",
            "best_label", "best_correct", "goals_pick", "goals_correct",
            "btts_pick", "btts_correct", "smart_label", "smart_side", "smart_correct",
        ) if c in done.columns]
        tail = done.sort_values("kickoff").tail(max_graded)
        for _, row in tail.iterrows():
            bits = [f"{row.get('home')} vs {row.get('away')}"]
            if "gameweek" in cols and pd.notna(row.get("gameweek")):
                bits.append(f"GW{int(row['gameweek'])}")
            bits.append(f"pick={row.get('pick')} result={row.get('result')}")
            if "correct" in cols and pd.notna(row.get("correct")):
                bits.append("1X2=" + ("hit" if int(row["correct"]) == 1 else "miss"))
            for label, flag in (
                ("best", "best_correct"), ("goals", "goals_correct"),
                ("btts", "btts_correct"), ("smart", "smart_correct"),
            ):
                if flag in cols and pd.notna(row.get(flag)):
                    bits.append(f"{label}=" + ("hit" if int(row[flag]) == 1 else "miss"))
            lines.append("- " + "; ".join(bits))

    if not upcoming.empty:
        lines.append("Upcoming / locked picks (not yet graded):")
        cols_u = [c for c in (
            "kickoff", "gameweek", "home", "away", "pick", "p_h", "p_d", "p_a",
            "best_label", "best_p", "goals_pick", "goals_p", "btts_pick", "btts_p",
            "smart_label", "smart_side", "smart_edge",
        ) if c in upcoming.columns]
        head = upcoming.sort_values("kickoff").head(max_upcoming)
        for _, row in head.iterrows():
            bits = [f"{row.get('home')} vs {row.get('away')}"]
            if pd.notna(row.get("gameweek")):
                bits.append(f"GW{int(row['gameweek'])}")
            bits.append(f"pick={row.get('pick')}")
            if pd.notna(row.get("best_label")):
                bits.append(f"best={row.get('best_label')}")
            if pd.notna(row.get("goals_pick")):
                bits.append(f"goals={row.get('goals_pick')}")
            if pd.notna(row.get("btts_pick")):
                bits.append(f"btts={row.get('btts_pick')}")
            if pd.notna(row.get("smart_label")):
                edge = row.get("smart_edge")
                edge_s = f" edge={float(edge):.0%}" if pd.notna(edge) else ""
                bits.append(f"smart={row.get('smart_label')}{edge_s}")
            lines.append("- " + "; ".join(bits))

    return "\n".join(lines)


def fetch_web_snippets(query: str, *, limit: int = 3, timeout: float = 8.0) -> str:
    """Lightweight DuckDuckGo HTML search; returns short text snippets or empty."""
    q = (query or "").strip()
    if not q:
        return "WEB_CONTEXT: (empty query)"
    url = f"https://html.duckduckgo.com/html/?q={quote_plus(q)}"
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(url, headers={"User-Agent": "plpred-ask-ai/1.0"})
            resp.raise_for_status()
            html = resp.text
    except Exception as exc:  # noqa: BLE001 — soft-fail for chat UX
        return f"WEB_CONTEXT: (search failed: {type(exc).__name__})"

    # Very small parser: pull result titles/snippets from DDG HTML classes.
    titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', html, flags=re.I | re.S)
    snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|td|div)>', html, flags=re.I | re.S)
    clean = []
    for i in range(min(limit, max(len(titles), len(snippets)))):
        title = re.sub(r"<[^>]+>", "", titles[i] if i < len(titles) else "").strip()
        snip = re.sub(r"<[^>]+>", "", snippets[i] if i < len(snippets) else "").strip()
        if title or snip:
            clean.append(f"- {title}: {snip}" if title else f"- {snip}")
    if not clean:
        return "WEB_CONTEXT: (no snippets parsed)"
    return "WEB_CONTEXT:\n" + "\n".join(clean)


def system_prompt(*, external: bool) -> str:
    if external:
        return (
            "You are Ask AI for PL Predictor. External mode is ON. "
            "Prefer MODEL_CONTEXT for anything about this project's predictions and track record. "
            "You may use WEB_CONTEXT and general knowledge for other questions. "
            "When mixing sources, label what comes from the model log vs external web. "
            "Do not claim guaranteed betting profits."
        )
    return (
        "You are Ask AI for PL Predictor. External mode is OFF. "
        "Answer ONLY using MODEL_CONTEXT below (this project's frozen prediction log and markets). "
        "Do not use outside sports knowledge, news, or invented odds. "
        "If the answer is not in MODEL_CONTEXT, say you don't know from the model log and "
        "suggest Track record / Upcoming tabs. "
        "For best-bet questions, rank using frozen Best/Smart/Goals/BTTS picks and historical hit rates in context. "
        "Do not claim guaranteed betting profits."
    )


def chat_completion(
    provider: str,
    api_key: str,
    messages: list[dict[str, str]],
    *,
    model_context: str,
    web_context: str | None = None,
    external: bool = False,
    timeout: float = 60.0,
) -> str:
    """Call GPT / Claude / Gemini with the user's key. Raises ValueError on bad input/API errors."""
    key = (api_key or "").strip()
    if not key:
        raise ValueError("API key is required.")
    prov = (provider or "").strip()
    if prov not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}. Choose one of {PROVIDERS}.")

    sys = system_prompt(external=external)
    ctx = model_context
    if external and web_context:
        ctx = f"{model_context}\n\n{web_context}"
    full_system = f"{sys}\n\n{ctx}"

    if prov == "GPT":
        return _openai_chat(key, full_system, messages, timeout=timeout)
    if prov == "Claude":
        return _anthropic_chat(key, full_system, messages, timeout=timeout)
    return _gemini_chat(key, full_system, messages, timeout=timeout)


def _openai_chat(api_key: str, system: str, messages: list[dict[str, str]], *, timeout: float) -> str:
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "system", "content": system}] + messages,
        "temperature": 0.3,
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
        )
        if resp.status_code >= 400:
            raise ValueError(f"OpenAI error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def _anthropic_chat(api_key: str, system: str, messages: list[dict[str, str]], *, timeout: float) -> str:
    payload = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 1024,
        "system": system,
        "messages": messages,
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        if resp.status_code >= 400:
            raise ValueError(f"Anthropic error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
    parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
    return "\n".join(parts).strip()


def _gemini_chat(api_key: str, system: str, messages: list[dict[str, str]], *, timeout: float) -> str:
    # Flatten to a single user turn with history for the free generateContent API.
    history_lines = [f"{m['role'].upper()}: {m['content']}" for m in messages]
    contents = [{"role": "user", "parts": [{"text": system + "\n\n" + "\n".join(history_lines)}]}]
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.0-flash:generateContent?key={api_key}"
    )
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, headers={"Content-Type": "application/json"}, json={"contents": contents})
        if resp.status_code >= 400:
            raise ValueError(f"Gemini error {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Unexpected Gemini response: {json.dumps(data)[:300]}") from exc
