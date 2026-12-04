"""High-risk action guard (NFR-002). A deny-list: the FIRST layer of protection, not the only one.

Rule of thumb for the prototype: allow ordinary office actions, refuse anything that deletes in
bulk, changes system settings, or runs shell commands.

Hardening (found by `run check hotkey-check` probes — each of these used to slip through):
  * key-name aliases: pyautogui accepts shiftleft/ctrlright/altleft/winleft/option/del/...
    so {"shiftleft", "del"} must be treated as Shift+Delete
  * full-width / compatibility characters: "ｒｍ －ｒｆ /" is NFKC-normalised to "rm -rf /"
  * Windows synonyms and admin tools: rd /s, Format-Volume, bcdedit, vssadmin delete, ...

Known limits (say so in the report): a deny-list cannot anticipate every destructive input.
Week 2 adds an app allow-list per task and user confirmation for risky steps.
"""
from __future__ import annotations

import ntpath
import re
import unicodedata

from .schema import Action
from .system import EXECUTABLE_EXTENSIONS

# pyautogui key names -> one canonical name, so aliases can't bypass the hotkey list
KEY_ALIASES = {
    "ctrlleft": "ctrl", "ctrlright": "ctrl", "control": "ctrl",
    "shiftleft": "shift", "shiftright": "shift",
    "altleft": "alt", "altright": "alt", "option": "alt", "optionleft": "alt", "optionright": "alt",
    "winleft": "win", "winright": "win", "super": "win", "windows": "win", "cmd": "command",
    "del": "delete", "escape": "esc",
}

# Hotkeys that bypass the recycle bin, kill the session, or open privileged tools.
BLOCKED_HOTKEYS = [
    {"shift", "delete"},             # permanent delete (Windows)
    {"ctrl", "alt", "delete"},
    {"ctrl", "shift", "esc"},        # task manager
    {"command", "alt", "esc"},       # force quit (mac; option == alt)
    {"command", "shift", "delete"},  # empty trash (mac)
    {"win", "x"},                    # power-user menu
    {"win", "l"},                    # lock screen: agent loses the desktop
    {"win", "r"},                    # Run dialog: arbitrary commands
]

BLOCKED_TEXT_PATTERNS = [
    r"\brm\s+-[a-z]*r",                 # rm -rf
    r"\bdel\s+/[sq]",                   # del /s
    r"\b(rmdir|rd)\s+/s",               # rmdir /s, rd /s
    r"\bformat\s+[a-z]:",
    r"\bformat-volume\b",
    r"\bclear-disk\b",
    r"\bmkfs",
    r"\bshutdown\b",
    r"\breg\s+(add|delete)\b",
    r"\bsudo\b",
    r"\bchmod\s+-r\b|\bchown\b",
    r"\bdiskpart\b",
    r"\bbcdedit\b",
    r"\bvssadmin\s+delete\b",
    r"\bcipher\s+/w\b",
    r"\btakeown\b",
    r"remove-item\b.*-(recurse|r)\b",
    r"curl\s+.*\|\s*(sh|bash)",
    r"\binvoke-expression\b|\biex\s*\(",
]
_TEXT_RE = [re.compile(p, re.IGNORECASE) for p in BLOCKED_TEXT_PATTERNS]


def canonical_keys(keys: list[str]) -> set[str]:
    return {KEY_ALIASES.get(k.lower(), k.lower()) for k in keys}


def normalize_text(text: str) -> str:
    """NFKC folds full-width/compatibility forms ('ｒｍ －ｒｆ' -> 'rm -rf'); collapse whitespace runs."""
    t = unicodedata.normalize("NFKC", text)
    return re.sub(r"[ \t　]+", " ", t)


class SafetyViolation(Exception):
    pass


class SafetyGuard:
    def __init__(self, max_text_len: int = 500, extra_text_patterns: list[str] | None = None):
        self.max_text_len = max_text_len
        self.text_res = _TEXT_RE + [re.compile(p, re.IGNORECASE) for p in (extra_text_patterns or [])]

    def check(self, action: Action) -> None:
        """Raise SafetyViolation if the action must not run."""
        if action.action == "open_path":            # system channel: documents and web pages only
            target = action.text.strip()
            low = target.lower()
            if "://" in low and not low.startswith(("http://", "https://")):
                raise SafetyViolation(f"open_path: only http(s) addresses, not {target.split(':', 1)[0]!r}")
            if "://" not in low:
                ext = ntpath.splitext(low)[1]
                if ext in EXECUTABLE_EXTENSIONS or not ext:
                    raise SafetyViolation(f"open_path: {ext or 'no extension'} is not a document - never opened")
        if action.action == "attach_path":          # a FILE that leaves the machine: documents only
            target = action.text.strip()
            ext = ntpath.splitext(target.lower())[1]
            if "://" in target or ext in EXECUTABLE_EXTENSIONS or not ext:
                raise SafetyViolation(f"attach_path: {ext or 'no extension'} - only documents are sent")
        if action.action == "hotkey":
            ks = canonical_keys(action.keys)
            for bad in BLOCKED_HOTKEYS:
                if bad <= ks:
                    raise SafetyViolation(f"blocked hotkey {'+'.join(action.keys)}")
        if action.action == "type":
            if len(action.text) > self.max_text_len:
                raise SafetyViolation(f"text too long ({len(action.text)} > {self.max_text_len})")
            norm = normalize_text(action.text)
            for r in self.text_res:
                if r.search(action.text) or r.search(norm):
                    raise SafetyViolation(f"blocked text pattern '{r.pattern}'")
