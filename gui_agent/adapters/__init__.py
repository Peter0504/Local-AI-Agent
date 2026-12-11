"""Application adapters (see base.py). Which app uses which adapter is set in config:

    apps:
      微信:
        processes: [Weixin.exe, WeChat.exe]
        adapter: wechat          # -> WeChatAdapter, with this whole entry as its config
        hints: ...               # an app with only hints gets the generic AppAdapter

    adapters = build_adapters(cfg["apps"])        # {process (lower case): adapter}
    adapter = for_process(adapters, "Weixin.exe") # the generic one if the app has none

A new app = a config entry (+ an adapter class registered in ADAPTERS if it needs checks).
"""
from __future__ import annotations

from .base import AppAdapter, is_send
from .notepad import NotepadAdapter
from .wechat import WeChatAdapter

ADAPTERS: dict[str, type[AppAdapter]] = {"wechat": WeChatAdapter, "notepad": NotepadAdapter}
GENERIC = AppAdapter()


def build_adapters(apps_cfg: dict) -> dict[str, AppAdapter]:
    """config `apps:` -> {process (lower case): adapter}. Fails loudly on a config that would
    silently switch a safety check off: an unknown adapter name, or `send_to` on an app whose
    adapter cannot read a chat (the generic one would ignore it)."""
    out: dict[str, AppAdapter] = {}
    for name, spec in (apps_cfg or {}).items():
        if not isinstance(spec, dict):
            continue
        kind = spec.get("adapter")
        if kind is not None and kind not in ADAPTERS:
            raise ValueError(f"apps.{name}.adapter {kind!r} is unknown; known: {', '.join(ADAPTERS)}")
        if spec.get("send_to") and kind is None:
            raise ValueError(f"apps.{name}.send_to needs an adapter that can read the chat (e.g. adapter: wechat)")
        if kind is None and not spec.get("hints") and not spec.get("blocked_titles"):
            continue
        adapter = ADAPTERS.get(kind, AppAdapter)(spec)
        for proc in spec.get("processes", []):
            out[proc.lower()] = adapter
    return out


def for_process(adapters: dict[str, AppAdapter], process: str | None) -> AppAdapter:
    return adapters.get((process or "").lower(), GENERIC)


__all__ = ["ADAPTERS", "AppAdapter", "NotepadAdapter", "WeChatAdapter", "build_adapters", "for_process", "is_send"]
