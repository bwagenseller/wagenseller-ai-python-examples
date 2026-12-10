#!/usr/bin/env python3
"""CS-30: the reasoning-effort setting - config key, '!reason:<effort>' command, and what each template is sent.

Why
---
2026-12-08: Qwen 3.8's chat template takes 'reasoning_effort' ('xhigh' default, 'medium', 'low'), and Muse Glimmer's
takes free-text 'reasoning_strength' ('high' default). The owner asked for a toggle, defaulting to the highest level:
a 'reasoning_effort' key in the system / server config, plus a per-turn override, '!reason:low' / ':medium' / ':high'.
The portable levels are translated per model, because Qwen 3.8 rejects any value but its own three ('high' must become
'xhigh'), and a model without an effort variable (Qwen 3.6, Gemma 4, Qwen 3) must be left exactly as it was.

What it proves
--------------
* normalize_effort(): canonical names, case, the 'xhigh' / 'extra-high' aliases; anything else is refused.
* supports_effort(): needs the scheme AND the variable in the template - so Qwen 3.8 yes, Qwen 3.6 no, though the
  two share a scheme.
* set_thinking(): with reasoning on, sends the translated effort to a supporting model; sends nothing extra to any
  other model; never sends an effort with reasoning off; and with no effort leaves the kwargs exactly as before
  this change. thinking_enabled() stays right even when Muse Glimmer's 'low' effort equals its 'off' kwargs.
* LlamaUtils.report_and_remove_reason_keyword(): '!reason', '!reason:LOW', mid-sentence, an unknown level (reported,
  not fatal), and no ':low' left behind in the prompt.
* LlamaUtils.resolve_reasoning_effort(): default 'high', aliases accepted, bad values refused with a ValueError naming
  the key. (The server loaders themselves are covered by golden_kb_server_config.py.)

No model is loaded: stand-in objects carry only the metadata and the installed-formatter attribute the module reads.
Runs in the llama env:  python check_reasoning_effort.py
"""
import os
import sys

# testlib finds the library under test and this machine's paths (tests/README.md).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from testlib import settings  # noqa: E402
settings.use_src()

from amadeo_utils.ai.llm.llama.llama_utils import LlamaUtils  # noqa: E402  (before chat_template: CUDA ordering)
from amadeo_utils.ai.llm.llama import chat_template as CT  # noqa: E402

failures = []


def check(ok, label, detail=""):
    """Prints one PASS/FAIL line and records a failure."""
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"\n        {detail}" if not ok and detail else ""))
    if not ok:
        failures.append(label)


def raises(fn, *args):
    """True if fn(*args) raises ValueError."""
    try:
        fn(*args)
    except ValueError:
        return True
    return False


class FakeFormatter:
    """The part of ChatTemplateFormatter that set_thinking() touches."""

    def __init__(self):
        self.template_kwargs = {}
        self.thinking = None


class FakeLlm:
    """Stands in for a loaded llama_cpp.Llama: an architecture, a chat-template text, and an installed formatter."""

    def __init__(self, architecture: str, template: str):
        self.metadata = {"general.architecture": architecture, "tokenizer.chat_template": template}
        setattr(self, CT._HANDLER_FORMATTER_ATTR, FakeFormatter())

    @property
    def kwargs(self):
        return getattr(self, CT._HANDLER_FORMATTER_ATTR).template_kwargs


# Only the presence of the variable name matters to supports_effort(); these fragments stand in for the real templates.
QWEN38 = lambda: FakeLlm("qwen35", "{%- set e = reasoning_effort|default('xhigh') %}{% if enable_thinking %}")
# Qwen 4 (CS-32): 'xhigh' / 'high' / 'low' / 'off', default 'high', no 'medium'.
QWEN4 = lambda: FakeLlm("qwen4exp", "{%- set reasoning_effort = reasoning_effort | default(none) -%}{% if enable_thinking %}")
QWEN36 = lambda: FakeLlm("qwen35moe", "{% if enable_thinking is defined and enable_thinking is false %}")
MUSE = lambda: FakeLlm("muse-glimmer", "{%- set rs = reasoning_strength if reasoning_strength is defined %}")
GEMMA = lambda: FakeLlm("gemma4", "{% if enable_thinking %}<|channel>")
QWEN3 = lambda: FakeLlm("qwen3", "{% if enable_thinking is defined and enable_thinking is false %}")

print("normalize_effort")
for given, want in [("low", "low"), ("MEDIUM", "medium"), (" high ", "high"), ("xhigh", "high"),
                    ("extra-high", "high"), ("med", "medium")]:
    check(CT.normalize_effort(given) == want, f"{given!r} -> {want!r}")
for bad in ["huge", "", None, 3, "x-high-ish"]:
    check(raises(CT.normalize_effort, bad), f"{bad!r} is refused")
check(CT.DEFAULT_EFFORT == "high" and LlamaUtils.REASONING_EFFORT == "high", "the default is 'high'")

print("supports_effort")
check(CT.supports_effort(QWEN38()), "Qwen 3.8 (qwen35, template has reasoning_effort): yes")
check(not CT.supports_effort(QWEN36()), "Qwen 3.6 (qwen35moe, same scheme, no variable in template): no")
check(CT.supports_effort(MUSE()), "Muse Glimmer (reasoning_strength): yes")
check(not CT.supports_effort(GEMMA()) and not CT.supports_effort(QWEN3()), "Gemma 4 and Qwen 3: no")

print("set_thinking")
llm = QWEN38()
CT.set_thinking(llm, True, "high")
check(llm.kwargs == {"enable_thinking": True, "reasoning_effort": "xhigh"}, "Qwen 3.8, on, high -> xhigh", llm.kwargs)
CT.set_thinking(llm, True, "low")
check(llm.kwargs == {"enable_thinking": True, "reasoning_effort": "low"}, "Qwen 3.8, on, low -> low", llm.kwargs)
CT.set_thinking(llm, True, "medium")
check(llm.kwargs == {"enable_thinking": True, "reasoning_effort": "medium"}, "Qwen 3.8, on, medium", llm.kwargs)
CT.set_thinking(llm, False, "low")
check(llm.kwargs == {"enable_thinking": False}, "Qwen 3.8, off: no effort sent (its template would ignore it)", llm.kwargs)
CT.set_thinking(llm, True)
check(llm.kwargs == {"enable_thinking": True}, "Qwen 3.8, on, no effort: unchanged from before CS-30", llm.kwargs)
check(raises(CT.set_thinking, llm, True, "huge"), "an unknown effort is refused, not sent to the template")

llm = QWEN4()
check(CT.supports_effort(llm), "Qwen 4 (qwen4exp, template has reasoning_effort): yes")
for effort, want in [("high", "xhigh"), ("medium", "high"), ("low", "low")]:
    CT.set_thinking(llm, True, effort)
    check(llm.kwargs == {"enable_thinking": True, "reasoning_effort": want}, f"Qwen 4, on, {effort} -> {want}", llm.kwargs)
CT.set_thinking(llm, False, "high")
check(llm.kwargs == {"enable_thinking": False}, "Qwen 4, off: no effort sent (the template raises on false + an effort)",
      llm.kwargs)
CT.set_thinking(llm, True)
check(llm.kwargs == {"enable_thinking": True}, "Qwen 4, on, no effort: the template's own default ('high')", llm.kwargs)

llm = QWEN36()
CT.set_thinking(llm, True, "low")
check(llm.kwargs == {"enable_thinking": True}, "Qwen 3.6, on, low: nothing extra sent", llm.kwargs)

llm = MUSE()
CT.set_thinking(llm, True, "medium")
check(llm.kwargs == {"reasoning_strength": "medium"}, "Muse Glimmer, on, medium", llm.kwargs)
CT.set_thinking(llm, True, "low")
check(llm.kwargs == {"reasoning_strength": "low"}, "Muse Glimmer, on, low", llm.kwargs)
check(CT.thinking_enabled(llm), "Muse Glimmer, on at low: thinking_enabled() is still True (kwargs equal 'off')")
CT.set_thinking(llm, False)
check(llm.kwargs == {"reasoning_strength": "low"} and not CT.thinking_enabled(llm), "Muse Glimmer, off")
CT.set_thinking(llm, True, "high")
check(llm.kwargs == CT.scheme_for(llm)["think_on"], "Muse Glimmer, on, high: same as its old 'think_on'", llm.kwargs)

llm = GEMMA()
CT.set_thinking(llm, True, "low")
check(llm.kwargs == {"enable_thinking": True}, "Gemma 4, on, low: nothing extra sent", llm.kwargs)

print("'!reason[:effort]' parsing")
P = "!reason"
for text, want in [
    ("!reason what now?", (True, None, None, " what now?")),
    ("!reason:low what now?", (True, "low", None, " what now?")),
    ("!REASON:Medium what now?", (True, "medium", None, " what now?")),
    ("!reason:xhigh what now?", (True, "high", None, " what now?")),
    ("tell me !reason:high please", (True, "high", None, "tell me  please")),
    ("!reason:huge what now?", (True, None, "huge", " what now?")),
    ("no command here", (False, None, None, "no command here")),
]:
    got = LlamaUtils.report_and_remove_reason_keyword(text, P)
    check(got == want, f"{text!r}", f"got {got!r}, want {want!r}")
check(LlamaUtils.report_and_remove_reason_keyword("!reason:low !medium story", P)[3] == " !medium story",
      "'!reason:low' does not swallow a following length prefix")

print("config")
check(LlamaUtils.resolve_reasoning_effort("XHigh") == "high", "resolve_reasoning_effort accepts 'XHigh'")
try:
    LlamaUtils.resolve_reasoning_effort("max")
    check(False, "resolve_reasoning_effort refuses 'max'")
except ValueError as e:
    check("reasoning_effort" in str(e), "resolve_reasoning_effort refuses 'max', naming the key", str(e))
check(LlamaUtils.resolve_reasoning_effort(LlamaUtils.REASONING_EFFORT) == "high", "the class default resolves")

print(f"\n{len(failures)} failure(s)")
sys.exit(len(failures))
