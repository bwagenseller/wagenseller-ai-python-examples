#!/usr/bin/env python3
"""CS-32: a model whose think / tool-call tags are CONTROL tokens still shows them in its generated text.

Why
---
2026-12-10: Qwen 4's GGUFs flag '<think>' and '</think>' as control tokens, where Qwen 3.x had them as ordinary
user-defined tokens. llama-cpp-python detokenizes generated text with special=False, which drops control tokens, so
a reasoning turn came back as 'deliberation...x = 0.05.**$0.05**' with no '</think>' between deliberation and reply.
split_reasoning() then returned no reply at all, and the stream filter would have shown nothing (or everything).
The same held for '<tool_call>' / '</tool_call>': the parser matches whole '<tool_call>' blocks, so every Qwen 4 tool
call was missed and its bare '<function=...>' text shown as the reply. install_chat_handler() now wraps the model's
'detokenize' via render_control_protocol_tags().

What it proves
--------------
* With control-token think and tool-call tags, the wrapped 'detokenize' renders the tags as text - alone, mid-sequence, and with
  'prev_tokens' - and every other token (another control token included) exactly as before.
* split_reasoning() on the resulting text separates deliberation from reply again, and parse_tool_calls() finds the call.
* A model whose tags are ordinary tokens (Qwen 3.x) is left unwrapped, as is a model with no '<think>' scheme.
* Wrapping twice does not double-wrap; an explicit special=True call is passed straight through.

No model is loaded: a stand-in tokenizer with a seven-entry vocabulary plays the GGUF, and the control-token lookup
(which needs a real llama.cpp vocabulary) is replaced.
Runs in the llama env (chat_template is imported from the library under test):  python check_control_think_tags.py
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


# A made-up vocabulary: 100/101 are the think tags, 103/104 the tool-call tags, 102 is some other control token, the
# rest are text (5 is a whole <function=...> block, which is ordinary multi-token text in a real Qwen vocabulary).
VOCAB = {100: b"<think>", 101: b"</think>", 102: b"<|im_end|>", 103: b"<tool_call>", 104: b"</tool_call>",
         1: b"The ball", 2: b" is", 3: b" $0.05", 4: b".",
         5: b"\n<function=get_weather>\n<parameter=city>\nReading\n</parameter>\n</function>\n"}
TAGS = {b"<think>": 100, b"</think>": 101, b"<tool_call>": 103, b"</tool_call>": 104}


class FakeLlm:
    """Stands in for a loaded llama_cpp.Llama: architecture metadata, tokenize() for the tags, and detokenize()
    that - like llama-cpp-python - drops control tokens unless special=True."""

    def __init__(self, architecture: str, control_ids):
        self.metadata = {"general.architecture": architecture}
        self.control_ids = set(control_ids)
        self.calls = []          # (tokens, prev_tokens, special) of every call to the ORIGINAL detokenize

    def tokenize(self, text: bytes, add_bos: bool = True, special: bool = False):
        return [TAGS[text]] if special and text in TAGS else [ord(c) for c in text.decode()]

    def detokenize(self, tokens, prev_tokens=None, special: bool = False) -> bytes:
        self.calls.append((list(tokens), prev_tokens, special))
        return b"".join(VOCAB[t] for t in tokens if special or t not in self.control_ids)


# The real lookup reads llama.cpp's vocabulary; here, a token is control if the fake model says so.
CT._is_control_token = lambda llm, token_id: token_id in llm.control_ids

REASONING, ANSWER = [1, 2, 3, 4], [3, 4]

# Qwen 4: both tags (and <|im_end|>) are control tokens.
q4 = FakeLlm("qwen4exp", control_ids=[100, 101, 102, 103, 104])
check(sorted(CT.control_protocol_tag_ids(q4)) == [100, 101, 103, 104],
      "qwen4exp: both think tags and both tool-call tags found as control tokens", f"got {CT.control_protocol_tag_ids(q4)}")
check(CT.render_control_protocol_tags(q4) is True, "qwen4exp: detokenize is wrapped")
text = q4.detokenize(REASONING + [101] + ANSWER).decode()
check(text == "The ball is $0.05.</think> $0.05.", "the closing tag is rendered between deliberation and reply", repr(text))
check(q4.detokenize([101]) == b"</think>", "a lone tag token (as streaming sends it) is rendered")
check(q4.detokenize([1, 102, 2]) == b"The ball is", "another control token is still dropped, as before")
check(q4.detokenize([1, 2]) == b"The ball is", "text without tags is unchanged")
check(q4.detokenize([101], special=True) == b"</think>" and q4.calls[-1] == ([101], None, True),
      "an explicit special=True call goes straight through")
q4.calls.clear()
q4.detokenize([2, 101, 3], prev_tokens=[1])
check([c[1] for c in q4.calls] == [[1], [1, 2], [1, 2, 101]], "prev_tokens grows run by run across the split",
      f"got {q4.calls}")
reasoning, reply = CT.split_reasoning(text, q4, thinking=True)
check(reasoning == "The ball is $0.05." and (reply or "").strip() == "$0.05.",
      "split_reasoning() separates deliberation and reply again", f"got {(reasoning, reply)!r}")

# A tool call: '<tool_call>' / '</tool_call>' must survive, or the parser (which matches whole blocks) sees nothing.
call_text = q4.detokenize([103, 5, 104]).decode()
check(call_text.startswith("<tool_call>") and call_text.rstrip().endswith("</tool_call>"),
      "a tool call keeps its <tool_call> wrapper", repr(call_text))
parsed = CT.parse_tool_calls(call_text, q4, tools=[])
check([c["name"] for c in parsed.calls] == ["get_weather"] and parsed.calls[0]["arguments"] == {"city": "Reading"},
      "parse_tool_calls() finds the call and its argument", f"got {parsed!r}")

wrapped = q4.detokenize
check(CT.render_control_protocol_tags(q4) is True and q4.detokenize is wrapped, "a second call does not double-wrap")

# Qwen 3.8: think tags are ordinary tokens, so nothing changes.
q38 = FakeLlm("qwen35", control_ids=[102])
original = q38.detokenize
check(CT.render_control_protocol_tags(q38) is False and q38.detokenize == original,
      "qwen35: ordinary think tags - detokenize left alone")

# A model without a '<think>' scheme is never touched, even if its vocabulary has such control tokens.
gemma = FakeLlm("gemma4", control_ids=[100, 101])
original = gemma.detokenize
check(CT.render_control_protocol_tags(gemma) is False and gemma.detokenize == original,
      "gemma4: not a <think> scheme - detokenize left alone")

print(f"\n{len(failures)} failure(s)")
sys.exit(len(failures))
