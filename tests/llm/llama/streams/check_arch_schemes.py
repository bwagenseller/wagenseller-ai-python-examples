#!/usr/bin/env python3
"""CS-30: every known reasoning architecture maps to its own scheme, never the unknown-model default.

Why
---
2026-12-08: Qwen 3.8 printed its reasoning as the role-play reply. Its GGUF reports
'general.architecture' = 'qwen35' (27B, dense), where Qwen 3.6 reports 'qwen35moe' (35B-A3B, mixture
of experts). chat_template._SCHEMES had only 'qwen35moe', so Qwen 3.8 silently fell through to
_DEFAULT_SCHEME: no 'enable_thinking' kwarg (which its template reads as ON, at full effort), no stop
strings, no tool scheme, and the reasoning filters treated it as a model with no reasoning mode at all.
Nothing raised; the only symptom was deliberation on screen.

What it proves
--------------
* Each architecture we support resolves to a real scheme (not _DEFAULT_SCHEME) with reasoning on/off
  template variables and turn-ending stop strings.
* 'qwen35' (Qwen 3.8) and 'qwen35moe' (Qwen 3.6) get the identical scheme, tool syntax included; likewise the
  dense 'qwen3' (Qwen3-32B) and 'qwen3moe', the original Qwen 3 release, which had the same gap.
* With 'qwen35', the reasoning filters behave as they do for Qwen 3.6: a closed '<think>' block is
  removed, and a reasoning turn cut off before '</think>' yields no answer rather than the deliberation.
* An unknown architecture still gets the default (the fall-through itself is intended, just not for
  models we know about).

No model is loaded: a stand-in object carries only the GGUF metadata the module reads.
Runs in the llama env (chat_template is imported from the library under test):  python check_arch_schemes.py
"""
import os
import sys

# testlib finds the library under test and this machine's paths (tests/README.md).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from testlib import settings  # noqa: E402
settings.use_src()

from amadeo_utils.ai.llm.llama import chat_template as CT  # noqa: E402

failures = []


def check(ok, label, detail=""):
    """Prints one PASS/FAIL line and records a failure."""
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"\n        {detail}" if not ok and detail else ""))
    if not ok:
        failures.append(label)


class FakeLlm:
    """Stands in for a loaded llama_cpp.Llama: chat_template only reads '.metadata' to pick a scheme."""

    def __init__(self, architecture: str):
        self.metadata = {"general.architecture": architecture}


# Every architecture with a reasoning mode that the stream / role-play / knowledge-base code supports.
KNOWN = ["qwen4exp", "qwen35", "qwen35moe", "qwen3", "qwen3moe", "gemma4", "muse-glimmer"]

for arch in KNOWN:
    scheme = CT.scheme_for(FakeLlm(arch))
    check(scheme is not CT._DEFAULT_SCHEME, f"{arch}: has its own scheme, not the unknown-model default")
    check(bool(scheme["think_on"]) and bool(scheme["think_off"]), f"{arch}: reasoning can be switched on and off",
          f"think_on={scheme['think_on']} think_off={scheme['think_off']}")
    check(bool(CT.stop_tokens(FakeLlm(arch))), f"{arch}: has turn-ending stop strings")

# Qwen 3.8 must be handled exactly like Qwen 3.6.
q38, q36 = FakeLlm("qwen35"), FakeLlm("qwen35moe")
check(CT.scheme_for(q38) == CT.scheme_for(q36), "qwen35 (Qwen 3.8) and qwen35moe (Qwen 3.6) share one scheme",
      f"qwen35={CT.scheme_for(q38)} qwen35moe={CT.scheme_for(q36)}")
check(CT.tool_scheme_for(q38) == CT.TOOL_SCHEME_QWEN_XML, "qwen35: tool calls parsed as Qwen XML",
      f"got {CT.tool_scheme_for(q38)}")
check(CT.supports_thinking(q38), "qwen35: supports_thinking() is True")

# The filters, on output shaped like what Qwen 3.8 produced in the CS-30 repro (the prompt opened '<think>').
ANSWER = "Cut the throttle and let the engines idle."
closed = "The user asks about the engines. Stay in character, 2-3 sentences.\n</think>\n\n" + ANSWER
cut_off = "The user asks about the engines. Stay in character, 2-3 sentences. Maybe mention"
check(CT.strip_reasoning(closed, q38, thinking=True) == ANSWER, "qwen35: a closed think block is stripped",
      f"got {CT.strip_reasoning(closed, q38, thinking=True)!r}")
check(CT.strip_reasoning(cut_off, q38, thinking=True) == "",
      "qwen35: reasoning cut off before </think> is not kept as the answer",
      f"got {CT.strip_reasoning(cut_off, q38, thinking=True)!r}")

def stream_through(text: str, thinking: bool) -> str:
    """Feeds 'text' to a ReasoningStreamFilter in three chunks, as a stream would, and returns what it released."""
    stream = CT.ReasoningStreamFilter(q38, thinking=thinking)
    return "".join(stream.feed(piece) for piece in [text[:40], text[40:90], text[90:]]) + stream.flush()


# Reasoning off: the template pre-closes the think block, so the model's output is the reply and is shown as is.
shown = stream_through(ANSWER, thinking=False)
check(shown.strip() == ANSWER, "qwen35: a normal turn's reply is shown whole", f"shown {shown!r}")

# Reasoning on ('!reason'): the deliberation is shown as readable text, then the answer, with no raw '</think>'.
shown = stream_through(closed, thinking=True)
check("</think>" not in shown and shown.strip().endswith(ANSWER) and shown.startswith("The user asks"),
      "qwen35: a '!reason' turn shows the deliberation, then the answer, without protocol tags", f"shown {shown!r}")

# Dense Qwen 3 ('qwen3', e.g. Qwen3-32B) had the same fall-through; it is handled like the MoE 'qwen3moe'.
check(CT.scheme_for(FakeLlm("qwen3")) == CT.scheme_for(FakeLlm("qwen3moe")), "qwen3 (dense) and qwen3moe share one scheme")

# CS-32 (2026-12-10): Qwen 4 reports 'qwen4exp'. Same as Qwen 3.6 / 3.8 except the effort translation, and its
# template writes the think tags with no newlines ('<think>' opened in the prompt, '</think>' with no padding).
q4 = FakeLlm("qwen4exp")
s4, s38 = CT.scheme_for(q4), CT.scheme_for(q38)
check({k: v for k, v in s4.items() if k != "effort"} == {k: v for k, v in s38.items() if k != "effort"},
      "qwen4exp shares Qwen 3.8's scheme apart from effort", f"qwen4exp={s4} qwen35={s38}")
check(CT.tool_scheme_for(q4) == CT.TOOL_SCHEME_QWEN_XML, "qwen4exp: tool calls parsed as Qwen XML")
q4_closed = "Short answer wanted. Two sentences.</think>" + ANSWER
check(CT.strip_reasoning(q4_closed, q4, thinking=True) == ANSWER, "qwen4exp: a closed think block with no newlines is stripped",
      f"got {CT.strip_reasoning(q4_closed, q4, thinking=True)!r}")
check(CT.strip_reasoning(cut_off, q4, thinking=True) == "", "qwen4exp: reasoning cut off before </think> is not kept",
      f"got {CT.strip_reasoning(cut_off, q4, thinking=True)!r}")

# The fall-through still exists for genuinely unknown models.
check(CT.scheme_for(FakeLlm("some-future-arch")) is CT._DEFAULT_SCHEME, "an unknown architecture gets the default")

print(f"\n{len(failures)} failure(s)")
sys.exit(len(failures))
