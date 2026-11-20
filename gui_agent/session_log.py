"""Local JSONL session log (early version of FR-404). Never sent anywhere."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime


class SessionLog:
    def __init__(self, root: str):
        self.dir = os.path.join(root, datetime.now().strftime("session_%Y%m%d_%H%M%S"))
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "events.jsonl")

    def write(self, kind: str, **data) -> None:
        rec = {"t": time.time(), "kind": kind, **data}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
