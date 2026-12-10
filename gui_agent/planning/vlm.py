"""Local multimodal model client (FR-202): LangChain ChatOllama -> Ollama running on THIS machine.

NFR-001: no cloud API. `base_url` must be a loopback address; anything else is refused, so a
config typo can never send a screenshot off the machine. Model weights are pulled once
(`ollama pull <model>`), after that Ollama works offline.

    vlm = build_vlm(cfg["vlm"])
    r = vlm.ask("Where is the Save button? JSON only.", image=screenshot)
    r.text, r.seconds, r.sent_size        # sent_size = the exact image size the model received
"""
from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

from PIL import Image

LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def prepare_image(img: Image.Image, max_side: int = 1280, multiple: int = 32) -> Image.Image:
    """Resize for the model: long side <= max_side, both sides a multiple of 32.

    Qwen-family vision encoders cut the image into 32x32-pixel blocks and resize anything else
    themselves. Sending a size they accept unchanged means the model sees EXACTLY this image,
    so a pixel answer from the model can be mapped back without guessing its internal resize."""
    img = img.convert("RGB")
    s = min(1.0, max_side / max(img.size))
    w = max(multiple, int(img.width * s) // multiple * multiple)
    h = max(multiple, int(img.height * s) // multiple * multiple)
    return img if (w, h) == img.size else img.resize((w, h), Image.LANCZOS)


def _data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass
class VLMReply:
    text: str
    seconds: float
    model: str
    sent_size: tuple[int, int] | None = None     # (w, h) of the image the model actually got
    meta: dict = field(default_factory=dict)      # Ollama response metadata (token counts, timings)


class VLMClient:
    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434", temperature: float = 0.0,
                 num_ctx: int = 8192, max_side: int = 1280, think: bool = False, keep_alive: str = "10m",
                 timeout: float = 180.0, num_predict: int = 300):
        host = urlparse(base_url).hostname
        if host not in LOOPBACK:
            raise ValueError(f"vlm.base_url {base_url!r} is not this machine (NFR-001: no remote model calls)")
        if "cloud" in model.lower():
            # Ollama also offers "*-cloud" / ":cloud" models: the LOCAL server forwards them to Ollama's
            # servers, so a loopback URL alone does not keep the screenshot on this machine.
            raise ValueError(f"model {model!r} is an Ollama cloud model (NFR-001: weights must run locally)")
        from langchain_ollama import ChatOllama

        self.model, self.base_url, self.max_side, self.keep_alive = model, base_url, max_side, keep_alive
        # temperature 0: the same screen gives the same answer (reproducible tests).
        # reasoning=False: Qwen3.5 "thinking" would add hundreds of tokens per step = seconds of latency.
        # num_predict: hard cap on answer length - a rambling small model can't stall a step for a minute.
        self.llm = ChatOllama(model=model, base_url=base_url, temperature=temperature, num_ctx=num_ctx,
                              reasoning=think, keep_alive=keep_alive, num_predict=num_predict,
                              client_kwargs={"timeout": timeout})

    def ask(self, prompt: str, image: Image.Image | None = None, system: str | None = None,
            json_mode: bool = False, schema: dict | None = None, num_predict: int | None = None) -> VLMReply:
        """json_mode: Ollama constrains decoding to valid JSON (idea from local-computer-use-agent, which
        sends "format": "json"), so a small model cannot answer in prose.
        schema: a JSON schema instead (preferred). Plain "json" lets a model emit whitespace forever
        until Ollama aborts ("token repeat limit reached"); a schema fixes the keys and their types.
        Either way the content is still checked by parse.py - valid JSON is not a valid action.
        num_predict: a different answer-length cap for this one call (a summary needs more than an action)."""
        from langchain_core.messages import HumanMessage, SystemMessage

        content: list[dict] = [{"type": "text", "text": prompt}]
        sent = None
        if image is not None:
            sent_img = prepare_image(image, self.max_side)
            sent = sent_img.size
            content.append({"type": "image_url", "image_url": {"url": _data_url(sent_img)}})
        messages = ([SystemMessage(content=system)] if system else []) + [HumanMessage(content=content)]
        t0 = time.perf_counter()
        llm = self.llm if num_predict is None else self.llm.model_copy(update={"num_predict": num_predict})
        r = llm.invoke(messages, format=schema or ("json" if json_mode else None))
        text = str(r.content) or str(r.additional_kwargs.get("reasoning_content", ""))  # some models answer only there
        return VLMReply(text, time.perf_counter() - t0, self.model, sent, dict(r.response_metadata))

    def check(self) -> str | None:
        """None = Ollama answers and the model is pulled; else a sentence saying what to do.
        Measured: an evaluation ran 24 tasks with Ollama not started - each step "REFUSED: model call
        failed: ConnectError", 0/23 written into the history as if the agent had failed."""
        import ollama

        try:
            names = [m.model for m in ollama.Client(host=self.base_url, timeout=5).list().models]
        except Exception as e:  # noqa: BLE001  connection refused, timeout, ...
            return (f"Ollama is not reachable at {self.base_url} ({type(e).__name__}) - start it "
                    f"(open the Ollama app, or run: ollama serve)")
        if not any(n == self.model or n.split(":")[0] == self.model for n in names):
            return f"model {self.model!r} is not in Ollama - run: ollama pull {self.model}"
        return None

    def loaded(self) -> dict | None:
        """Ollama's view of this model while loaded: total size and how much of it is on the GPU.
        size_vram < size means part of it spilled to the CPU (much slower)."""
        import ollama

        for m in ollama.Client(host=self.base_url).ps().models:
            if m.model == self.model or m.model.split(":")[0] == self.model:
                return {"size": m.size, "size_vram": m.size_vram}
        return None


    def warm(self, timeout: float = 300.0) -> float:
        """Load the model into memory now (Ollama: an empty request loads it and returns) -> seconds.
        Measured (Week 4): the first call after Ollama had unloaded the model - the planner's, text
        only - ran into the 60 s timeout while the weights were loading; the task then ran without a
        plan and failed. The same task 4 minutes later (model loaded): planned and done in 14 s.
        Already loaded: returns in milliseconds."""
        import ollama

        t0 = time.perf_counter()
        ollama.Client(host=self.base_url, timeout=timeout).generate(model=self.model, prompt="",
                                                                    keep_alive=self.keep_alive)
        return time.perf_counter() - t0

    def unload(self) -> None:
        """Free the model's VRAM now (Ollama: empty request with keep_alive=0), e.g. before loading
        another model, so each one is measured with the GPU to itself."""
        import ollama

        ollama.Client(host=self.base_url).generate(model=self.model, prompt="", keep_alive=0)


class FakeVLM:
    """Scripted replies for tests: no Ollama, no GPU. Records every call."""

    def __init__(self, replies, max_side: int = 1280):
        self.replies, self.max_side, self.model = list(replies), max_side, "fake"
        self.calls: list[dict] = []

    def ask(self, prompt, image=None, system=None, json_mode=False, schema=None, num_predict=None) -> VLMReply:
        sent = prepare_image(image, self.max_side).size if image is not None else None
        self.calls.append({"prompt": prompt, "system": system, "sent_size": sent, "json_mode": json_mode,
                           "schema": schema, "num_predict": num_predict})
        text = self.replies.pop(0) if self.replies else ""
        if isinstance(text, Exception):
            raise text                                   # e.g. Ollama aborting a degenerate answer
        return VLMReply(text(prompt) if callable(text) else text, 0.0, self.model, sent)

    def check(self):
        return None

    def loaded(self):
        return None

    def unload(self):
        pass


def build_vlm(cfg: dict, model: str | None = None) -> VLMClient:
    """From the `vlm:` config section; `model` overrides cfg["model"] (e.g. to compare models)."""
    return VLMClient(model=model or cfg["model"], base_url=cfg.get("base_url", "http://127.0.0.1:11434"),
                     temperature=cfg.get("temperature", 0.0), num_ctx=cfg.get("num_ctx", 8192),
                     max_side=cfg.get("max_side", 1280), think=cfg.get("think", False),
                     keep_alive=cfg.get("keep_alive", "10m"), timeout=cfg.get("timeout", 180),
                     num_predict=cfg.get("num_predict", 300))
