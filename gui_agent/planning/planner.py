"""Task decomposition (Week 2, task c / FR-203): one instruction -> 1-4 ordered GOAL STATES.

Goal states ("记事本已打开并在最前面"), not actions ("点击开始菜单"): a state can be checked on the
screen, and the step prompt shows only the current one, so a small model is never asked to plan
and act in the same answer (idea from local-computer-use-agent). Text only: no screenshot needed,
so it is fast.
"""
from __future__ import annotations

import re

from .parse import extract_json

# "Only if not done yet" phrasings (MAKE SURE). Measured: qwen3.5:4b called "如果还没在文件传输助手里
# 发过 X 就发一条，发过就不用了" DO IT NOW. These patterns decide first - visible, testable, the same
# every time; the model's must_act is only used when none of them matches.
_CONDITIONAL = [re.compile(p, re.I) for p in (
    r"如果.{0,30}(还没|没有|未|尚未|还未|没)",
    r"若.{0,30}(未|没)",
    r"确保|保证.{0,10}有",
    r"除非",
    r"(过|了|有|在)\s*(的话)?\s*[，,]?\s*(就|则)?\s*(不用|别|不要|无需|不必|不需要)",
    r"没有才|没.{0,6}才",
    r"\bif\b.{0,60}\b(not|n't|never)\b",
    r"\b(make sure|ensure|unless|only if|if not already|otherwise do nothing)\b",
)]


def looks_conditional(task: str) -> bool:
    """Does the instruction only ask for a STATE ("send it if not sent yet")?"""
    return any(p.search(task or "") for p in _CONDITIONAL)

PLAN_SCHEMA = {
    "type": "object",
    # must_act FIRST: decided before the plan is written (written after, a "send it" plan biased it)
    "properties": {"must_act": {"type": "boolean"},
                   "subtasks": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4}},
    "required": ["must_act", "subtasks"],
}

# The example is a task unrelated to the test tasks (a model may copy an example), and in Chinese:
# measured with a placeholder rule ("<app> is open and in front") the model wrote "<Chrome> is open
# and in front", in English, for a Chinese task.
PLAN_PROMPT = """Break this computer task into 1 to 4 ordered GOAL STATES that can be seen on the screen.
- A goal state describes what the screen looks like when it is reached, not a click.
- If an application is needed, the first state says that this application is open and in front.
- The last state is the RESULT the user wants to see (results shown, file opened, message sent,
  window closed) - never just "text typed". If that is already the first state, use only one.
- No extra states (no settings, no checking, no closing) unless the task asks for them.
- Use real application names and write in the SAME LANGUAGE as the task.
must_act: true  = the task asks to DO it now, even if the result already exists ("发一次", "再保存",
                  "send it now" - most tasks);
          false = the task only asks for a STATE; if it is already so, nothing must be done
                  ("如果还没…就…", "确保…", "make sure…", "if not already…").
Applications that can be opened: {apps}

Examples:
task: 用画图画一个圆 -> {{"must_act": true, "subtasks": ["画图已打开并在最前面", "画布上有一个圆"]}}
task: 在微信里给李四发 明天见 -> {{"must_act": true, "subtasks": ["微信已打开并显示与李四的聊天", "聊天记录里出现已发送的消息 明天见"]}}
task: 如果桌面上还没有 周计划.txt 就新建一个 -> {{"must_act": false, "subtasks": ["桌面上有 周计划.txt"]}}

Task: {task}

Reply with JSON only: {{"must_act": true, "subtasks": ["...", "..."]}}"""


def plan_task_full(vlm, task: str, apps: list[str]) -> tuple[list[str], bool, str | None]:
    """(subtasks, must_act, error). must_act: must the action happen in THIS run (True, the default)
    or is an already-reached state enough (False)? "现在发一次X" vs "如果还没发过X就发" - same words,
    opposite answers when X is already in the chat. On any failure: the task itself as one subtask,
    must_act True (the safe reading: an old result never passes as new work); `error` says why."""
    try:
        r = vlm.ask(PLAN_PROMPT.format(task=task, apps=", ".join(apps) or "(none)"), schema=PLAN_SCHEMA)
    except Exception as e:  # noqa: BLE001  planning must never stop the agent
        return [task], not looks_conditional(task), f"{type(e).__name__}: {e}"
    obj = extract_json(r.text)
    subs = obj.get("subtasks") if isinstance(obj, dict) else None
    if not isinstance(subs, list):
        return [task], not looks_conditional(task), f"no subtasks in reply: {r.text.strip()[:120]!r}"
    # a conditional phrasing decides (rule); otherwise the model - and only an explicit false = "state"
    must_act = False if looks_conditional(task) else obj.get("must_act") is not False
    subs = [s.strip() for s in subs if isinstance(s, str) and s.strip()][:4]
    return (subs, must_act, None) if subs else ([task], not looks_conditional(task), "empty plan")


def plan_task(vlm, task: str, apps: list[str]) -> tuple[list[str], str | None]:
    """(subtasks, error) - for callers that only need the plan."""
    subs, _, err = plan_task_full(vlm, task, apps)
    return subs, err
