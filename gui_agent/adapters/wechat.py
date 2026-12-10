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

import re

from ..perception.layout import ui_scale
from .base import AppAdapter, is_send

# "给 X 发…" / "发(消息)给 X" / "send … to X": the person a chat task is for
_RECIPIENT = [re.compile(r"给\s*(.+?)\s*(?:发|回复|回个|传)"),
              re.compile(r"发(?:送)?(?:一条|个)?(?:消息|信息|微信)?给\s*([^\s，,。:：！!]+(?: [A-Za-z]+)*)"),
              re.compile(r"\bsend\b.*?\bto\s+(.+?)(?:\s+(?:on|in|via)\b|[,.;:]|$)", re.I)]

# the user insists on sending again ("发送过了也再发一次", "重新发", "send it again"). Not "然后再发…"
# (= "and then send", an order of steps, not "again")
_RESEND = re.compile(r"(?<!然后)(?<!之后)(?<!接着)再(?:次)?(?:发|传)|重新(?:发|传)|重发|也(?:要)?(?:再)?发|"
                     r"仍(?:然)?(?:要)?发|照样发|还是(?:要)?发|\bagain\b|\bresend\b|once more", re.I)


def resend_asked(task: str) -> bool:
    """Does the task say to send it even if it is already there?"""
    return bool(_RESEND.search(task or ""))


class _SendStop(Exception):
    """send_file stops here: the message says what was seen (nothing more is done)."""


def _norm(s: str) -> str:
    return "".join((s or "").split()).lower()


class WeChatAdapter(AppAdapter):
    name = "wechat"
    processes = ("weixin.exe", "wechat.exe")

    PANE_LEFT = 305                             # chat pane starts here (list ends at x 300)
    TITLE_BAND = {"left": PANE_LEFT, "top": 30, "bottom": 80}   # title row: text centre y 55
    CONV_TOP = 80                               # conversation below the title row
    BOX_TOP, BOX_BOTTOM = 150, 45               # message box: between 150 and 45 above the bottom
    PLACEHOLDERS = ("语音输入",)                # grey hint in an EMPTY box: "长按鼠标 语音输入"
    TITLE_ZOOM = None                           # = the OCR engine's own region_zoom (EasyOCR x2, RapidOCR x1)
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
        """OCR items of one strip of the window: from the WHOLE-window pass if it read any text there
        (no extra OCR; measured: RapidOCR reads the chat title in the whole pass at confidence 1.00),
        else read again on its own - enlarged as suits the engine - once per perception (measured:
        EasyOCR's whole pass missed the title "文件传输助手" completely)."""
        whole = [it for it in p.ocr_items if box[0] <= it.bbox.x1 and box[1] <= it.bbox.center[1] <= box[3]
                 and box[0] <= it.bbox.center[0] <= box[2]]
        if self.ocr is None or any(len("".join(it.text.split())) >= 2 for it in whole):
            return whole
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

    def chat_for(self, task: str) -> str | None:
        """The allowed chat (send_to) a task means: the one it names, else the only one there is."""
        named = [n for n in self.send_to if n in (task or "")]
        return named[0] if named else (self.send_to[0] if len(self.send_to) == 1 else None)

    def app_names(self) -> list[str]:
        """Names to open the app with (open_app; the allowed apps decide which one exists)."""
        return [*(self.cfg.get("aliases") or []), "微信", "WeChat"]

    def resend_asked(self, task: str) -> bool:
        return resend_asked(task)

    def chat_problem(self, chat: str) -> str | None:
        """A part that sends to `chat`: None if it is an allowed chat, else why not (nothing is done)."""
        if not self.send_to or _norm(chat) in {_norm(c) for c in self.send_to}:
            return None
        return (f"这个任务要在微信里给 {chat!r} 发送，但只允许发给：{' / '.join(self.send_to)}"
                f"（config apps.微信.send_to）。没有做任何操作。")

    def send_file(self, path, chat, again, app, p, act, look, say) -> tuple[str, str]:
        """Send ONE local file in the chat `chat`, every step checked on the screen; any surprise =
        stop and say what (a wrong send is worse than none). act(action, perception) runs one action,
        look(tag) perceives again, say(line) prints progress. -> ("sent" | "already" | "failed", message)
          1. WeChat to the front (open_app)          2. the chat open: its title read by the program;
             else ONE click on it in the chat list     3. already in the chat and the task does not say
             "again" -> not sent (the user's rule)     4. the message box empty (left-over text goes along)
          5. click the box, paste the file (CF_HDROP + Ctrl+V): its card must be in the box
          6. the title still the allowed chat -> Enter: the card must leave the box
        Measured before (the model doing these steps, 4 runs): clicked the OLD file message and called
        it sent, pasted into Chrome twice, never pressed Enter."""
        name = path.replace("\\", "/").rsplit("/", 1)[-1]

        def run(a, q):
            r = act(a, q)
            if not r.success:
                raise _SendStop(f"NOT sent: {a.get('action')} failed - {r.error}")

        try:
            run({"action": "open_app", "app": app}, p)
            p = look("f1")
            if ((p.window or {}).get("process") or "").lower() not in self.processes:
                raise _SendStop(f"NOT sent: WeChat is not in front (window {(p.window or {}).get('title')!r})")
            if not self.is_chat(p, [chat]):
                pos = self.find_in_list(p, chat)
                if pos is None:
                    raise _SendStop(f"NOT sent: '{chat}' is not in WeChat's chat list on the left - pin it "
                                    f"there (置顶) once, then run again")
                run({"action": "click", "x": int(pos[0]), "y": int(pos[1])}, p)
                p = look("f2")
                if not self.is_chat(p, [chat]):
                    raise _SendStop(f"NOT sent: clicked '{chat}' in the chat list, but the chat title reads "
                                    f"{''.join(self.chat_title(p)) or 'nothing readable'!r}")
            say(f"the chat '{chat}' is open (title read by the program)")
            conv0, box0 = self.file_count(p, name)
            if conv0 and not again:
                return "already", (f"ALREADY THERE: '{name}' is already in the chat '{chat}' - not sent again "
                                   f"(write 再发一次 in the task to send it anyway)")
            if box0 or self.input_box_text(p):
                run(self.box_point(p), p)
                run({"action": "hotkey", "keys": ["ctrl", "a"]}, p)
                run({"action": "key", "key": "backspace"}, p)
                p = look("f3")
                if self.input_box_text(p):
                    raise _SendStop(f"NOT sent: the message box is not empty and could not be cleared: "
                                    f"{self.input_box_text(p)[:2]}")
                say("cleared the message box (its text would have been sent with the file)")
            run(self.box_point(p), p)
            run({"action": "attach_path", "text": path}, p)
            for i in range(3):
                p = look(f"f4{i}")
                if self.file_count(p, name)[1]:
                    break
            else:
                raise _SendStop(f"NOT sent: pasted '{name}', but it did not appear in the message box")
            say(f"'{name}' is in the message box")
            if not self.is_chat(p, [chat]):
                raise _SendStop(f"NOT sent: the open chat is no longer '{chat}' - Enter not pressed")
            run({"action": "key", "key": "enter"}, p)
            for i in range(4):
                p = look(f"f5{i}")
                conv1, box1 = self.file_count(p, name)
                if not box1:
                    break
            else:
                raise _SendStop(f"NOT sent: pressed Enter, but '{name}' is still in the message box")
        except _SendStop as e:
            return "failed", str(e)
        seen = "" if conv1 > conv0 else " (its message was not read on the screen yet)"
        return "sent", f"SENT: '{name}' is now in the chat '{chat}' (checked by the program){seen} - do not send it again"

    def file_count(self, p, name: str) -> tuple[int, int]:
        """(file messages in the conversation, file cards in the message box) for a file name. A file
        card shows the name (+ size, a "PDF" icon) - containing it is enough. In the box a long name
        may be cut ("Guide SOP...pdf"), so there the start of the name counts."""
        s, size = ui_scale(p), p.image.size
        key = _norm(name)
        stem = _norm(name.rsplit(".", 1)[0])[:12] or key
        conv = box = 0
        for it in p.ocr_items:
            t, zone = _norm(it.text), self.zone(it.bbox, size, s)
            if "草稿" in t:
                continue
            conv += zone == "conv" and key in t
            box += zone == "box" and stem in t
        return conv, box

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

    def out_of_scope(self, task: str, plan: list[str]) -> str | None:
        """Before the FIRST action: a WeChat task that asks to message someone NOT in send_to cannot
        be done - say so at once. Measured: "给<a real contact>发送一条12345信息" -> 15 steps clicking
        through 6 real chats, '12345' typed into two of them as a draft; every send was refused
        (correctly), so the task could never succeed."""
        if not self.send_to:
            return None
        words = [w.lower() for w in ("微信", "WeChat", "Weixin", *(self.cfg.get("aliases") or []))]
        about = " ".join([task, *plan]).lower()
        if not any(w in about for w in words):
            return None
        # allowed names -> one placeholder first: "文件传输助手" itself contains 传 (a "给X传" pattern
        # cut it to "文件" and refused a valid task)
        text = task or ""
        for n in sorted(self.send_to, key=len, reverse=True):
            text = text.replace(n, "\u0001")
        # "给微信的文件传输助手发送" - the app's name in front of the chat is not a recipient (measured:
        # accept A09 refused 3/3 as "微信的\x01")
        app = re.compile(r"^(?:" + "|".join(re.escape(w) for w in words) + r")\s*(?:里|上|中)?\s*的?\s*", re.I)
        for rx in _RECIPIENT:
            m = rx.search(text)
            if m and app.sub("", m.group(1).strip()).strip() != "\u0001":
                return (f"这个任务要在微信里给 {m.group(1).strip()!r} 发消息，但只允许发给："
                        f"{' / '.join(self.send_to)}（config apps.微信.send_to）。没有做任何操作。")
        return None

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
