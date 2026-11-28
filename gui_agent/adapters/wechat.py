"""WeChat (微信) adapter. WeChat 4.x offers no UI Automation: the program sees it only through OCR,
so everything here is OCR + the window LAYOUT.

Layout unit: 96-DPI pixels measured from the window's EDGES (perception/layout.py: px = dip * scale),
not fractions of the window. Measured with scripts/wechat_title.py at 100 % (window 96, monitor 96,
WeChat per-monitor DPI aware), on a 1275 x 673 AND a 1920 x 1032 window:
  - the chat list ends at x 300 in BOTH (fixed width - a share of the window would be wrong)
  - title row: title text from x 313-317, centre y 55; window buttons above it (y ~16)
  - message box text ~124 above the bottom, toolbar / 发送 35 above it, last bubble ~195 above it
  - the whole-window OCR pass MISSED the Chinese title "文件传输助手" and most chat names ->
    the title is read from its own strip, enlarged (OCREngine.recognize_region)

Used by the agent (hints, check before sending) AND by the evaluation (evals/library.py: was it
sent? is the box empty?) - one reading of the screen for both, so they cannot disagree.
"""
from __future__ import annotations

from ..perception.layout import ui_scale
from .base import AppAdapter, is_send


class WeChatAdapter(AppAdapter):
    name = "wechat"
    processes = ("weixin.exe", "wechat.exe")

    PANE_LEFT = 305                             # chat pane starts here (list ends at x 300)
    TITLE_BAND = {"left": PANE_LEFT, "top": 30, "bottom": 80}   # title row: text centre y 55
    CONV_TOP = 80                               # conversation below the title row
    BOX_TOP, BOX_BOTTOM = 150, 45               # message box: between 150 and 45 above the bottom
    PLACEHOLDERS = ("语音输入",)                # grey hint in an EMPTY box: "长按鼠标 语音输入"
    TITLE_ZOOM = 2.0
    # Strips are only ever compared with KNOWN names, exactly ("文件传输助手" == title) - so a low
    # OCR confidence is acceptable there: measured, the x2 strip read "文件传输助手" correctly with
    # confidence 0.16 (the general 0.40 filter threw it away). A misread cannot become exactly an
    # allowed name; it can only make the check refuse.
    STRIP_MIN_CONFIDENCE = 0.05
    # Windows draws its own text over every window (measured: "激活 Windows" bottom right was read
    # as text in the message box) - never part of the app.
    OVERLAYS = ("激活 Windows", "激活Windows", "Activate Windows", "以激活 Windows")

    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)
        self.title_area = {**self.TITLE_BAND, **(self.cfg.get("chat_title_area") or {})}
        self.send_to = list(self.cfg.get("send_to") or [])

    # ------------------------------------------------------------------ reading the screen
    def context(self, p) -> dict:
        return {"chat": "".join(self.chat_title(p))}

    def _strip(self, p, box) -> list:
        """OCR items of one strip of the window: read ENLARGED when an OCR engine is attached (once per
        perception), else taken from the whole-window pass."""
        if self.ocr is None:
            return [it for it in p.ocr_items if box[0] <= it.bbox.x1 and box[1] <= it.bbox.center[1] <= box[3]]
        cache = p.__dict__.setdefault("_zoomed", {})
        key = tuple(int(v) for v in box)
        if key not in cache:
            cache[key] = self.ocr.recognize_region(p.image, box, zoom=self.TITLE_ZOOM,
                                                   min_confidence=self.STRIP_MIN_CONFIDENCE)
        return cache[key]

    def chat_title(self, p) -> list[str]:
        """Texts of the open chat's TITLE: the title row of the chat pane (right of the chat list, so
        the search box on the same row is excluded), read enlarged. Texts of < 2 characters are icons
        or window buttons OCR'd as glyphs ("口", "曰"); the title is the LEFTMOST group (it is
        left-aligned; icons sit at the right end of the row).
        Measured: the whole-window OCR read the timestamp "20:15" below as the topmost text and never
        saw "文件传输助手"; a "x > 140" rule took chat-list texts (x 261) for the chat pane."""
        a, s = self.title_area, ui_scale(p)
        box = (a["left"] * s, a["top"] * s, p.image.width, a["bottom"] * s)
        texts = sorted([(it.bbox, it.text.strip()) for it in self._strip(p, box)
                        if len("".join(it.text.split())) >= 2], key=lambda c: c[0].x1)
        if not texts:
            return []
        group = [texts[0]]                               # walk right while the texts are close together
        for b, t in texts[1:]:
            if b.x1 - group[-1][0].x2 > 2 * max(b.height, group[-1][0].height):
                break
            group.append((b, t))
        return [t for _, t in group]

    def is_chat(self, p, names) -> bool:
        """Is the open chat EXACTLY one of `names`? Equality, not "contains": a group called
        "文件传输助手测试群" is not 文件传输助手 (and WeChat adds "(361)" member counts to groups)."""
        title = "".join("".join(self.chat_title(p)).split())
        return bool(title) and title in {"".join(n.split()) for n in names}

    def find_in_list(self, p, name: str):
        """Centre of `name` in the chat list (read enlarged), or None - for opening a chat by a click."""
        s = ui_scale(p)
        key = "".join(name.split())
        for it in self._strip(p, (0, 0, self.PANE_LEFT * s, p.image.height)):
            if "".join(it.text.split()) == key:
                return it.bbox.center
        return None

    def zone(self, b, size, scale: float = 1.0) -> str | None:
        """'conv' / 'box' / None (chat list, title, toolbar) for a text box on a chat screenshot."""
        w, h = size
        cx, cy = b.center
        if cx < self.PANE_LEFT * scale:
            return None
        if self.CONV_TOP * scale < cy < h - self.BOX_TOP * scale:
            return "conv"
        if h - self.BOX_TOP * scale <= cy <= h - self.BOX_BOTTOM * scale:
            return "box"
        return None

    def count_sent(self, items, size, text: str, scale: float = 1.0) -> tuple[int, int]:
        """(in the conversation, in the message box). Conversation: the bubble must be EXACTLY the
        text - measured: "测试消息 9847文件传输助手" was sent and counted as "测试消息9847 sent".
        Box: containing it is enough. "[草稿] ..." drafts in the chat list are not messages."""
        key = "".join(text.split())
        conv = box = 0
        for it in items:
            t = "".join(it.text.split())
            if key not in t or "草稿" in t:
                continue
            zone = self.zone(it.bbox, size, scale)
            conv += zone == "conv" and t == key
            box += zone == "box"
        return conv, box

    def sent_messages(self, p, text: str) -> tuple[int, int]:
        return self.count_sent(p.ocr_items, p.image.size, text, ui_scale(p))

    def input_box_text(self, p) -> list[str]:
        """Texts in the message box (left-over text is SENT together with the next message); the
        grey placeholder of an empty box is not text."""
        s = ui_scale(p)
        return [it.text for it in p.ocr_items if self.zone(it.bbox, p.image.size, s) == "box"
                and len("".join(it.text.split())) >= 2
                and not any(x in it.text for x in self.PLACEHOLDERS + self.OVERLAYS)]

    def box_point(self, p) -> dict:
        """A click into the message box: middle of the chat pane, ~100 (96-DPI) above the bottom."""
        s, (w, h) = ui_scale(p), p.image.size
        return {"action": "click", "x": int((self.PANE_LEFT * s + w) / 2),
                "y": int(h - (self.BOX_TOP + self.BOX_BOTTOM) / 2 * s)}

    # ------------------------------------------------------------------ layer 2: before an action
    def check(self, d, p) -> str | None:
        """Enter / 发送 only while the open chat's title is one of `send_to` (dummy data only, PRD
        risk #4). Ctrl+F + name + Enter would open the FIRST search hit (for "李四" maybe a group),
        and measured: an Enter meant for the search landed in the message box and SENT the name.
        So no exception for searching - a chat is opened by clicking it."""
        if not self.send_to or not is_send(d):
            return None
        title = self.chat_title(p)
        if self.is_chat(p, self.send_to):
            return None
        seen = ", ".join(repr(t) for t in title[:3]) or "nothing readable"
        return (f"refused: messages may only be sent to {' / '.join(self.send_to)}, but the chat title "
                f"shows {seen}. Open that chat first: click it in the chat list (or ctrl+f, type its "
                f"name WITHOUT \\n, click the result)")
