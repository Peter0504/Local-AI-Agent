"""Summarize part (Week 4): the text of the search results page in front -> the local model writes a
short summary -> a .txt file the program saves and opens in Notepad.

No clicking through result links (measured, Week 3: the model opened links in new windows and did not
come back). The page text comes from the SAME perception every step uses (OCR + UIA), so the model
only gets text, never the screenshot - a text-only call, and the summary can only use what was read.
"""
from __future__ import annotations

import re

TOP_BAND = 0.12          # the top of the window: tabs, address bar, bookmarks - not page content
MAX_CHARS = 3500         # page text given to the model (num_ctx 8192 leaves room for the answer)
MIN_CHARS = 40           # less than this = nothing to summarize (page not loaded, blank)
# UIA controls whose NAME is page text. Not buttons / tabs / edits / panes: measured (Week 4, Chrome on
# Google) those gave "按语音搜索", "清除", the window name, the address (an Edit's value) and the
# Google account button - with the user's name and e-mail address - none of them search results.
TEXT_CONTROLS = ("TextControl", "HyperlinkControl")
# A line with an e-mail address or a mobile number is dropped, whatever control it came from: it is
# never search-result content, and the page text is given to the model and saved next to the log.
PRIVATE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|(?<!\d)1[3-9]\d{9}(?!\d)")

SUMMARY_PROMPT = """Below is the text read from a web search results page for: {query}
Write a short summary of what the results say, in the SAME language as "{query}":
- 3 to 5 lines, each line one fact or one item found, with the site name if the text shows it
- use ONLY the text below; if it does not say something, do not write it
- plain text, no markdown, no introduction

Page text:
{text}"""


def page_text(p) -> str:
    """The page's text, top to bottom, without the browser's own bar: OCR texts plus the names of UIA
    text / link controls (Edge reports page text through UIA, Chrome mostly does not), duplicates,
    bare addresses and lines with private data removed."""
    h = max(1, p.image.height)
    items = []
    for it in p.ocr_items:
        items.append((it.bbox.y1, it.bbox.x1, it.text))
    for e in p.ui_elements:
        name = getattr(e, "name", None)
        if e.control_type in TEXT_CONTROLS and getattr(e, "text_visible", True) and name and len(name.strip()) > 1:
            items.append((e.bbox.y1, e.bbox.x1, name))
    lines, seen = [], set()
    for y, x, s in sorted(items, key=lambda t: (round(t[0] / 12), t[1])):   # rows of ~12 px, left to right
        s = " ".join(str(s).split())
        key = s.lower()
        if y < TOP_BAND * h or not s or key in seen or PRIVATE.search(s) or key.startswith(("http://", "https://")):
            continue
        seen.add(key)
        lines.append(s)
    return "\n".join(lines)[:MAX_CHARS]


def clean_summary(text: str) -> str:
    """The model's answer as plain lines: markdown bullets / bold removed, empty lines dropped."""
    out = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*([-*•]|\d+[.)、])\s*", "", line.replace("**", "")).strip()   # bold first
        if line:
            out.append(line)
    return "\n".join(out)


def _grams(text: str) -> list[str]:
    """Chinese: every 2 characters in a row; other scripts: words of 3+ letters/digits (lower case)."""
    out = []
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        out += [run[i:i + 2] for i in range(len(run) - 1)]
    return out + [w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", text)]


def grounded(summary: str, page: str) -> float | None:
    """Share of the summary's 2-character pieces / words that occur in the page text the model was
    given - a measurable "did it write from the page?" (1.0 = every piece is on the page; invented
    facts lower it, rephrasing lowers it a little). None = nothing to compare."""
    grams, flat = _grams(summary), "".join(page.split()).lower()
    return round(sum(g in flat for g in grams) / len(grams), 2) if grams else None


def file_name(name: str, query: str) -> str:
    """The file to write: the task's name, or "<query> 总结.txt"; characters Windows forbids removed,
    always .txt (the summary is plain text - never an executable or a document format)."""
    base = (name or "").strip() or f"{query} 总结"
    base = re.sub(r'[\\/:*?"<>|\r\n\t]', "", base).strip(" .") or "搜索总结"
    if base.lower().endswith(".txt"):
        base = base[:-4]
    return base[:60] + ".txt"
