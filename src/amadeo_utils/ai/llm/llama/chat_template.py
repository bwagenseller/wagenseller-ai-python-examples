"""
Chat-template handling for llama-cpp-python.

Why this module exists
----------------------
'llama_utils.universal_token_count()' was written against 'Llama._format_chat_prompt()',
a method that does not exist and never has - it is absent from llama-cpp-python 0.3.9 and
from 0.3.35 alike. Every call to it therefore raised AttributeError and fell through to a
chain of hand-written, per-model token counters that had to be taught each new model's
delimiters by name. Models whose filename matched no branch ('gemma-4...', 'Muse-Glimmer...')
simply crashed on startup.

The fix is to do properly what that call was reaching for: render the conversation through
the chat template that is already embedded in the GGUF. llama.cpp stores it under the
'tokenizer.chat_template' metadata key, and llama-cpp-python exposes it on the loaded model
as 'llm.metadata'. Rendering it gives an exact prompt for any architecture - current or
future - with no per-model branching.

Thinking / reasoning
--------------------
llama-cpp-python 0.3.35 has no reasoning support whatsoever: no 'enable_thinking' parameter,
no 'chat_template_kwargs', no 'reasoning_content' field, and no '<think>' parsing. Those are
features of the separate 'llama-server' binary, not of the Python bindings. 'create_chat_completion()'
has a fixed signature with no '**kwargs', so there is no supported route for passing a template
variable through it.

What IS possible is to build our own formatter, bake the template variables into it, and hand
it to Llama(chat_handler=...). That is what ChatTemplateFormatter below does. Because the
variables are read at render time from a mutable attribute rather than frozen at construction,
a single installed handler can be toggled between reasoning and non-reasoning mode per turn.

Each model family spells the control differently, so the mapping lives in _SCHEMES:
  - Qwen 3.x   ('qwen35moe',    'enable_thinking' (bool). When false the template emits a
               'qwen35')        pre-closed '<think>\n\n</think>\n\n'; when true it emits a bare
                                opening '<think>\n' INTO THE PROMPT, so the model's own output
                                begins inside the block and contains no opening tag. Qwen 3.6
                                (35B-A3B, a mixture of experts) reports 'qwen35moe'; Qwen 3.8 (27B,
                                dense) reports 'qwen35' with a template that is otherwise compatible.
                                The two must stay mapped together: an architecture missing from
                                _SCHEMES gets no reasoning control at all, and since an undefined
                                'enable_thinking' means ON to these templates, the model then reasons
                                on every turn and its deliberation is shown as the reply (CS-30).
  - Qwen 4     ('qwen4exp')     'enable_thinking' (bool), as Qwen 3.x, but with no newlines: off
                                pre-closes '<think></think>', on opens a bare '<think>' in the prompt.
                                Qwen 4 ships no Jinja template upstream (it uses a tiktoken encoder);
                                the GGUF converters embed Qwen's 'tokenizer-compat' one. Same
                                '<|im_end|>' turn end and '<tool_call><function=...>' XML (CS-32).
                                Its GGUFs mark the think and tool-call tags as CONTROL tokens, which
                                llama-cpp-python drops from output; install_chat_handler() puts them
                                back (see render_control_protocol_tags()).
  - Gemma 4    ('gemma4')     'enable_thinking' (bool), with reasoning delimited by the
                                '<|channel>' / '<channel|>' pair.
  - Muse Glimmer ('muse-glimmer') 'reasoning_strength' (str), defaulting to 'high'. There is no
                                hard off switch - the template renders the value as a plain
                                instruction line in the system block - so 'low' is as quiet as
                                it gets. Reasoning arrives on a Harmony-style 'to=self' channel.

Reasoning effort
----------------
Some templates also take a reasoning EFFORT, which matters only once reasoning is on (a '!reason'
turn). This module speaks three portable levels - EFFORT_LEVELS, 'low' / 'medium' / 'high' - and
each scheme's 'effort' entry translates them into its own variable:
  - Qwen 3.8   'reasoning_effort': 'low' / 'medium' / 'xhigh' (its own default is 'xhigh', and it
               rejects any other value, so 'high' must be translated, not passed through).
  - Qwen 4     'reasoning_effort': 'low' / 'high' / 'xhigh' (plus 'off'; its default is 'high', and
               it has no 'medium', so the portable 'medium' maps to its 'high').
  - Muse Glimmer 'reasoning_strength': free text, rendered as 'Reasoning strength: <value>.'
Qwen 3.6 has the same scheme entry as 3.8 but no such variable in its template, so whether a model
supports effort is decided by its scheme AND by the variable actually appearing in its template
(supports_effort()). On every other model an effort is accepted and ignored. See set_thinking().

Import ordering
---------------
This module deliberately does NOT import llama_cpp at module scope. Importing llama_cpp loads
the llama.cpp shared library, which pins CUDA device ordering, and llama_utils must win that
race (see the comment at the top of llama_utils.py). Every llama_cpp import here is local to
the function that needs it, by which point the caller necessarily holds a loaded model anyway.
"""

import json
import re
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple


# --------------------------------------------------------------------------------------------------
# Reasoning schemes
# --------------------------------------------------------------------------------------------------

# Delimiter families. A scheme covers how a model marks reasoning in its OUTPUT and which
# template variable turns that reasoning off, which are separate concerns from the architecture
# name itself - several architectures can share one scheme.
SCHEME_QWEN = "qwen"            # <think> ... </think>
SCHEME_GEMMA_CHANNEL = "gemma"  # <|channel> ... <channel|>
SCHEME_HARMONY = "harmony"      # <|start|>assistant to=self<|message|> ... <|eom|>
SCHEME_NONE = "none"            # model has no reasoning mode

# Tool-call families: how a model spells a tool call in its OUTPUT. Separate from the reasoning
# scheme because the two vary independently (Qwen 3.6 shares Qwen's '<think>' reasoning but has
# its own call syntax). An architecture with no 'tools' entry has no tool support here - either
# its template has no tool protocol, or no parser has been written for it yet (CS-21: the first
# cut covers Muse-Glimmer, Qwen 3.6 and Gemma 4). See parse_tool_calls().
TOOL_SCHEME_ATEM = "atem"          # <atem:function_calls><atem:invoke name=...><atem:parameter name=...>
TOOL_SCHEME_QWEN_XML = "qwen_xml"  # <tool_call><function=NAME><parameter=P>...</parameter></function></tool_call>
TOOL_SCHEME_GEMMA = "gemma"        # <|tool_call>call:NAME{key:<|"|>str<|"|>,n:14}<tool_call|>

# Maps the GGUF's 'general.architecture' string to its reasoning scheme, the template kwargs
# that enable and disable reasoning, and the stop strings that end an assistant turn.
#
# A note on stop strings: they must NOT include a token that merely ends the reasoning segment,
# only ones that end the whole turn. Harmony's '<|eom|>' closes the 'to=self' message and
# '<|start|>' opens the answer that follows it - stopping on either would truncate the reply to
# nothing but its own deliberation.
# The Qwen 3.6 / 3.8 entry, shared because the two releases report different architecture names
# for what is, as far as this module is concerned, the same template: 'qwen35moe' for Qwen 3.6
# (35B-A3B, mixture of experts) and 'qwen35' for Qwen 3.8 (27B, dense). Both open '<think>' in the
# prompt, honour 'enable_thinking', end turns on '<|im_end|>', and spell tool calls as
# '<tool_call><function=...>' XML. Keeping one dict means a fix to either can't miss the other.
# 'effort' maps the portable EFFORT_LEVELS onto this template's own variable. Qwen 3.8's template
# reads 'reasoning_effort' and only accepts 'xhigh' / 'medium' / 'low'; Qwen 3.6's has no such
# variable, which supports_effort() detects from the template text rather than from the name.
_QWEN36_SCHEME: Dict[str, Any] = {
    "scheme": SCHEME_QWEN,
    "think_on": {"enable_thinking": True},
    "think_off": {"enable_thinking": False},
    "stops": ["<|im_end|>", "<|endoftext|>"],
    "tools": TOOL_SCHEME_QWEN_XML,
    "effort": {"param": "reasoning_effort", "values": {"low": "low", "medium": "medium", "high": "xhigh"}},
}

# Qwen 3 (the original release): 'qwen3moe' for the mixture-of-experts models, 'qwen3' for the
# dense ones (e.g. Qwen3-32B). Same '<think>' handling and 'enable_thinking' switch as Qwen 3.6, but
# its tool calls are Hermes-style JSON, which has no parser here yet - hence no 'tools' entry.
_QWEN3_SCHEME: Dict[str, Any] = {
    "scheme": SCHEME_QWEN,
    "think_on": {"enable_thinking": True},
    "think_off": {"enable_thinking": False},
    "stops": ["<|im_end|>", "<|endoftext|>"],
}

# Qwen 4 ('qwen4exp'; e.g. Qwen4-35B-A3B). The same '<think>' / 'enable_thinking' / '<|im_end|>' /
# Qwen-XML-tools shape as Qwen 3.6 / 3.8, so everything but 'effort' is shared with _QWEN36_SCHEME.
# Its 'reasoning_effort' accepts only 'xhigh' / 'high' / 'low' / 'off' (it defaults to 'high' and
# raises on anything else, 'medium' included), so the portable levels are translated: low -> low,
# medium -> high (its default, the nearest middle setting), high -> xhigh. 'off' is never sent:
# 'think_off' sends enable_thinking=False alone, which the template already treats as 'off', and it
# raises if enable_thinking=False arrives with any effort other than 'off'.
# Note 'qwen4exp' was first used by Qwen3.8-Flash-Next (2026-08); its template was not checked here.
_QWEN4_SCHEME: Dict[str, Any] = dict(
    _QWEN36_SCHEME,
    effort={"param": "reasoning_effort", "values": {"low": "low", "medium": "high", "high": "xhigh"}},
)

_SCHEMES: Dict[str, Dict[str, Any]] = {
    "qwen35moe": _QWEN36_SCHEME,    # Qwen 3.6
    "qwen35": _QWEN36_SCHEME,       # Qwen 3.8 (CS-30)
    "qwen4exp": _QWEN4_SCHEME,      # Qwen 4 (CS-32)
    "qwen3moe": _QWEN3_SCHEME,      # Qwen 3, mixture of experts
    "qwen3": _QWEN3_SCHEME,         # Qwen 3, dense (CS-30)
    "gemma4": {
        "scheme": SCHEME_GEMMA_CHANNEL,
        "think_on": {"enable_thinking": True},
        "think_off": {"enable_thinking": False},
        "stops": ["<turn|>", "<|turn>"],
        "tools": TOOL_SCHEME_GEMMA,
    },
    "muse-glimmer": {
        "scheme": SCHEME_HARMONY,
        "think_on": {"reasoning_strength": "high"},
        "think_off": {"reasoning_strength": "low"},
        "stops": ["<|eot|>", "<|return|>"],
        "tools": TOOL_SCHEME_ATEM,
        # Free text in the template; 'low' is also what 'think_off' uses, as this model has no real off switch.
        "effort": {"param": "reasoning_strength", "values": {"low": "low", "medium": "medium", "high": "high"}},
    },
}

# Applied when the architecture is unrecognised. Reasoning-free models render identically with
# or without these kwargs, so the safe default is to send none and strip the most common
# delimiter pair defensively.
_DEFAULT_SCHEME: Dict[str, Any] = {
    "scheme": SCHEME_QWEN,
    "think_on": {},
    "think_off": {},
    "stops": [],
}


# Cache for the one-off probe below; None means 'not yet determined'.
_TEMPLATE_KWARGS_SUPPORTED: Optional[bool] = None


def template_kwargs_supported() -> bool:
    """
    Reports whether the installed llama-cpp-python forwards template variables to the renderer.

    This is a real version floor, and a silent one. llama-cpp-python 0.3.9's
    'Jinja2ChatFormatter.__call__' accepts '**kwargs' and then does not pass them to
    'render()' - so 'enable_thinking=False' is accepted, ignored, and the model reasons anyway
    with nothing at all to indicate why. 0.3.35 forwards them correctly.

    Rather than compare version strings, this renders a one-line probe template and checks
    whether the variable actually arrived.

    Returns:
        bool: True if template variables reach the template.
    """
    global _TEMPLATE_KWARGS_SUPPORTED
    if _TEMPLATE_KWARGS_SUPPORTED is None:
        try:
            from llama_cpp.llama_chat_format import Jinja2ChatFormatter
            probe = Jinja2ChatFormatter(template="{{ probe_value }}", eos_token="", bos_token="")
            _TEMPLATE_KWARGS_SUPPORTED = (
                probe(messages=[{"role": "user", "content": ""}], probe_value="ok").prompt == "ok")
        except Exception:
            _TEMPLATE_KWARGS_SUPPORTED = False
    return _TEMPLATE_KWARGS_SUPPORTED


def model_architecture(llm) -> str:
    """
    Reads the architecture name the GGUF declares for itself.

    This is the same value as 'general.architecture' from the gguf reader - 'qwen35moe', 'qwen35',
    'gemma4', 'muse-glimmer' and so on. It is far more reliable than matching substrings
    against the model's filename, which breaks the moment a file is renamed or a new
    version number lands ('gemma-4' does not contain 'gemma-3').

    Args:
        llm: A loaded llama_cpp.Llama instance.

    Returns:
        str: The lowercased architecture name, or '' if the metadata is unavailable.
    """
    metadata = getattr(llm, "metadata", None) or {}
    return str(metadata.get("general.architecture", "")).strip().lower()


def scheme_for(llm) -> Dict[str, Any]:
    """
    Looks up the reasoning scheme for a loaded model.

    Args:
        llm: A loaded llama_cpp.Llama instance.

    Returns:
        dict: The matching entry from _SCHEMES, or _DEFAULT_SCHEME if the architecture
              is not one we know about.
    """
    return _SCHEMES.get(model_architecture(llm), _DEFAULT_SCHEME)


def stop_tokens(llm) -> List[str]:
    """
    Returns the architecture-appropriate stop strings for an assistant turn.

    The caller is expected to merge these with whatever conversational stops it already
    uses (a player name, 'User:', and so on) rather than replacing them.

    Args:
        llm: A loaded llama_cpp.Llama instance.

    Returns:
        list[str]: Stop strings; empty if the architecture is unknown.
    """
    return list(scheme_for(llm)["stops"])


# --------------------------------------------------------------------------------------------------
# Reasoning effort
# --------------------------------------------------------------------------------------------------

# The portable effort levels, lowest first. Each scheme's 'effort' entry translates them.
EFFORT_LEVELS: Tuple[str, ...] = ("low", "medium", "high")

# The level used when a config does not say. 'high' is every supporting template's own default
# (Qwen 3.8's 'xhigh', Muse Glimmer's 'high'), so leaving it unset renders exactly as before.
DEFAULT_EFFORT = "high"

# Other spellings accepted for a level, so that a config or a '!reason:...' prefix can use the
# model's own word for it ('xhigh') or the plain-English one ('extra-high').
_EFFORT_ALIASES = {"xhigh": "high", "extra-high": "high", "extrahigh": "high", "extra_high": "high",
                   "med": "medium"}


def normalize_effort(value) -> str:
    """
    Validates a reasoning effort and returns its canonical name, one of EFFORT_LEVELS.

    Args:
        value: The effort as written in a config or a command - case-insensitive, and the aliases
               in _EFFORT_ALIASES ('xhigh', 'extra-high', 'med') are accepted.

    Returns:
        str: 'low', 'medium' or 'high'.

    Raises:
        ValueError: If 'value' is not a string naming a known level.
    """
    if isinstance(value, str):
        name = value.strip().lower()
        name = _EFFORT_ALIASES.get(name, name)
        if name in EFFORT_LEVELS:
            return name
    raise ValueError(f"reasoning effort must be one of {', '.join(EFFORT_LEVELS)} (or 'xhigh'), not {value!r}.")


def supports_effort(llm) -> bool:
    """
    Reports whether this model's reasoning effort can be set.

    Needs both a scheme that knows the model's effort variable and a template that actually reads
    it. The second test is what tells Qwen 3.8 (whose template has 'reasoning_effort') apart from
    Qwen 3.6 (whose template does not), since they share a scheme.

    Args:
        llm: A loaded llama_cpp.Llama instance.

    Returns:
        bool: True if set_thinking()'s 'effort' argument will change what this model is told.
    """
    effort = scheme_for(llm).get("effort")
    if not effort:
        return False
    template = (getattr(llm, "metadata", None) or {}).get("tokenizer.chat_template") or ""
    return effort["param"] in template


def effort_kwargs(llm, effort: Optional[str]) -> Dict[str, Any]:
    """
    The template variables that set a reasoning effort for this model.

    Args:
        llm: A loaded llama_cpp.Llama instance.
        effort (str, optional): A level accepted by normalize_effort(); None for the template's own default.

    Returns:
        dict: e.g. {'reasoning_effort': 'xhigh'}; empty if 'effort' is None or the model does not support effort.

    Raises:
        ValueError: If 'effort' is not a known level.
    """
    if effort is None:
        return {}
    level = normalize_effort(effort)
    if not supports_effort(llm):
        return {}
    spec = scheme_for(llm)["effort"]
    return {spec["param"]: spec["values"][level]}


# --------------------------------------------------------------------------------------------------
# Stripping reasoning out of a generated response
# --------------------------------------------------------------------------------------------------

# The header opening a Harmony message, after its '<|start|>': an optional role, an optional recipient, then
# '<|message|>'. Anything before the first '<|message|>' in a segment that does not fit this is not a header.
_HARMONY_HEADER = re.compile(r"^\s*(?:assistant)?\s*(?:to=(?P<to>[\w.\-]+))?\s*<\|message\|>", re.DOTALL)
_HARMONY_CONTROL = re.compile(r"<\|(?:start|message|end|eom|eot|return|channel)\|>")


def _harmony_messages(text: str):
    """
    Splits Harmony-format output (Muse Glimmer) into deliberation and reply, by message recipient.

    The output is a run of messages, each opened by '<|start|>' and a header naming its recipient. The first has no
    '<|start|>' of its own, because the prompt already ended with '<|start|>assistant'. Messages to 'self' - and to
    tools - are deliberation; messages to 'user', or with no recipient, are the reply.

    Why classify by recipient rather than delete what looks like reasoning: an earlier version deleted 'to=self'
    spans and kept everything else, which let anything the model did not format as expected straight through.
    Captured from the real model under a '!short' prompt, four times out of four:

        ...Proceed.<|start|>enough? Let's give.<|start|>assistant to=user<|message|>Autumn, the year...

    - a message opened and then filled with more deliberation, no header at all. The fragment reached the screen and
    the chat history. Classifying every segment makes such fragments deliberation by construction.

    Args:
        text (str): Raw generated text.

    Returns:
        tuple[list[str], list[str]]: (deliberation parts, reply parts), control tokens removed. The reply parts are
            those addressed to 'user' if there are any, otherwise the unaddressed ones.
    """
    deliberation, to_user, unaddressed = [], [], []
    for i, segment in enumerate(text.split("<|start|>")):
        header = _HARMONY_HEADER.match(segment)
        if header is None:
            if i == 0:
                # The first segment may be headerless prose from a model that skipped the protocol and just
                # answered. A header still arriving (' to=se...') is neither yet.
                if segment.strip() and "<|message|>" not in segment and not segment.lstrip().startswith("to="):
                    unaddressed.append(segment)
            else:
                # A headerless segment after '<|start|>' is a malformed fragment: deliberation, never a reply.
                deliberation.append(_HARMONY_CONTROL.sub("", segment))
            continue
        # A header can arrive stacked on itself - ' to=user<|message|>to=user<|message|>...' - which Muse Glimmer
        # produced once its conversation history already held raw headers it could imitate (CS-18). Consume every
        # further header at the start of the body; the first one names the recipient.
        body = segment[header.end():]
        stacked = _HARMONY_HEADER.match(body)
        while stacked is not None and stacked.end() > 0:
            body = body[stacked.end():]
            stacked = _HARMONY_HEADER.match(body)
        body = _HARMONY_CONTROL.sub("", body)
        recipient = header.group("to")
        if recipient == "user":
            to_user.append(body)
        elif recipient is None:
            unaddressed.append(body)
        else:
            deliberation.append(body)
    return deliberation, (to_user if to_user else unaddressed)


def _harmony_answer(text: str) -> str:
    """
    The reply from Harmony-format output; see _harmony_messages().

    Args:
        text (str): Raw generated text.

    Returns:
        str: The reply; '' if no user-facing message was produced (for instance, the budget ran out mid-reasoning).
    """
    _, reply = _harmony_messages(text)
    return "\n\n".join(part.strip() for part in reply if part.strip()).strip()


# The label Gemma 4 writes at the start of its thought channel: '<|channel>thought\n...'.
_GEMMA_THOUGHT_LABEL = "thought"


def split_reasoning(text: str, llm=None, scheme: Optional[str] = None,
                    thinking: bool = True) -> Tuple[str, Optional[str]]:
    """
    Splits a response into its deliberation and its reply, both as readable text with the protocol markers removed.

    Used for displaying a '!reason' turn: the deliberation is shown, but without the raw '<|channel>', '</think>' or
    ' to=user<|message|>' markers that the models use to delimit it. Works on partial text as it streams in.

    Args:
        text (str): The raw generated text, possibly incomplete.
        llm: A loaded llama_cpp.Llama instance, used to infer the scheme.
        scheme (str, optional): One of the SCHEME_* constants, to override detection.
        thinking (bool): Whether reasoning was enabled for this generation. Only matters for Qwen, whose prompt opens
            the think block itself, so text with no closing tag is either all deliberation (on) or all reply (off).

    Returns:
        tuple[str, str | None]: (deliberation, reply). The reply is None while none of it has started.
    """
    if scheme is None:
        scheme = scheme_for(llm)["scheme"] if llm is not None else SCHEME_QWEN

    if scheme == SCHEME_HARMONY:
        deliberation, reply = _harmony_messages(text)
        reasoning = "\n".join(part.strip() for part in deliberation if part.strip())
        return reasoning, ("\n\n".join(part.strip() for part in reply if part.strip()) if reply else None)

    if scheme == SCHEME_GEMMA_CHANNEL:
        # Same parsing as the model's own 'strip_thinking' macro, but keeping both halves.
        reasoning_bits, reply_bits, reply_started = [], [], False
        parts = text.split("<channel|>")
        for i, part in enumerate(parts):
            if i > 0:
                reply_started = True     # a thought channel has closed; whatever follows is reply
            if "<|channel>" in part:
                before, thought = part.split("<|channel>", 1)
                reply_bits.append(before)
                label = thought.lstrip()
                if _GEMMA_THOUGHT_LABEL.startswith(label):
                    thought = ""         # the 'thought' label has not fully arrived yet
                elif label.startswith(_GEMMA_THOUGHT_LABEL) and label[len(_GEMMA_THOUGHT_LABEL):][:1].isspace():
                    thought = label[len(_GEMMA_THOUGHT_LABEL):]
                reasoning_bits.append(thought)
            else:
                reply_bits.append(part)
        if "<|channel>" not in text:
            reply_started = True         # no thought channel at all: it is all reply
        reply = "".join(reply_bits)
        return "\n".join(b.strip() for b in reasoning_bits if b.strip()), (reply if reply_started or reply.strip() else None)

    # SCHEME_QWEN and the unknown-architecture default.
    if "</think>" in text:
        reasoning, reply = text.rsplit("</think>", 1)
        return reasoning.replace("<think>", "").strip(), reply
    if "<think>" in text:
        before, reasoning = text.split("<think>", 1)
        return reasoning.strip(), (before if before.strip() else None)
    return (text.strip(), None) if thinking else ("", text)


def strip_reasoning(text: str, llm=None, scheme: Optional[str] = None,
                    thinking: Optional[bool] = None) -> str:
    """
    Removes a model's reasoning/deliberation from its response, leaving only the answer.

    This is needed even when reasoning has been suppressed at the template, as a backstop for
    models that emit a stray block anyway, and it is needed in full when the caller has
    deliberately turned reasoning back on but wants to display or store the answer alone.

    The Qwen case is the subtle one. Its template writes the OPENING '<think>' tag into the
    prompt, not the output, so the generated text looks like:

        some deliberation...</think>

        the actual answer

    - there is no opening tag to match. A naive '<think>.*?</think>' regex finds nothing and
    silently leaves the whole mess in place. Splitting on the closing tag is what actually works.

    Truncation is the other trap. With reasoning enabled, a model that runs out of token budget
    mid-thought never emits its closing marker at all, and without knowing reasoning was on there
    is no way to tell that from an ordinary reply - so the deliberation would be kept and saved as
    though it were the answer. Hence the 'thinking' argument: when reasoning was on and the
    closing marker never arrived, everything generated was deliberation, and the result is ''.

    Args:
        text (str): The raw generated response.
        llm: A loaded llama_cpp.Llama instance, used to infer the scheme and, if 'thinking' is
             not given, whether reasoning was switched on for this generation.
        scheme (str, optional): One of the SCHEME_* constants, to override detection.
        thinking (bool, optional): Whether reasoning was enabled for the generation that produced
             'text'. Pass it explicitly wherever the model is shared between threads - reading it
             back from the model afterwards can pick up another caller's setting.

    Returns:
        str: The response with any reasoning removed, stripped of surrounding whitespace.
    """
    if not text:
        return text

    if scheme is None:
        scheme = scheme_for(llm)["scheme"] if llm is not None else SCHEME_QWEN

    if llm is not None:
        if thinking is None:
            thinking = thinking_enabled(llm)
        # Only a model that genuinely has a reasoning mode can have been mid-thought. Without this,
        # a '!reason' turn on an ordinary model would have every reply discarded as 'truncated'.
        if not scheme_for(llm)["think_on"]:
            thinking = False
    thinking = bool(thinking)

    if scheme == SCHEME_GEMMA_CHANNEL:
        # A faithful port of the model's own 'strip_thinking' jinja macro: split on the closing
        # marker, and from any fragment containing an opening marker keep only what preceded it.
        pieces = []
        for part in text.split("<channel|>"):
            pieces.append(part.split("<|channel>")[0] if "<|channel>" in part else part)
        return "".join(pieces).strip()

    if scheme == SCHEME_HARMONY:
        return _harmony_answer(text)

    # SCHEME_QWEN and the unknown-architecture default.
    if "</think>" in text:
        # Everything up to and including the final closing tag is deliberation.
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        # Defensive: the model opened a block of its own. Remove it, and if it never closed,
        # everything from the tag onward was deliberation cut off by the token budget.
        text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.DOTALL)
    elif thinking:
        # Reasoning was on, so the prompt opened '<think>' and generation began inside it. No
        # closing tag means the budget ran out mid-thought: none of this is an answer.
        return ""
    return text.strip()


# --------------------------------------------------------------------------------------------------
# Tool calls
# --------------------------------------------------------------------------------------------------
#
# llama-cpp-python 0.3.35 has no tool-call parsing, for the same reason it has no reasoning
# support: that lives in the separate 'llama-server' binary. Passing 'tools=' to
# create_chat_completion() (without 'tool_choice') only renders the definitions into the prompt
# through the GGUF's template; the model's reply comes back as plain text in the model's own
# syntax, and this section turns that text back into calls.
#
# The syntax for each scheme was taken from the models' own templates, which render a past
# assistant tool call the way the model is trained to emit one. CS-21's
# 'tests/tool_call_fixtures.py' holds real examples and 'tests/check_tool_parsers.py' runs them.


class ToolParse(NamedTuple):
    """
    What a generation turned out to be.

    Attributes:
        kind (str): 'answer' - no tool call, 'text' is the reply;
                    'calls' - one or more complete tool calls in 'calls';
                    'malformed' - a call was started but cannot be parsed (typically cut off by
                    the token budget). The caller must not execute anything and must not show
                    the text as an answer.
        calls (list[dict]): {'name': str, 'arguments': dict} per call, in the order emitted.
        text (str): The user-facing text with reasoning and call syntax removed. For 'answer' it
                    is the reply; for 'calls' it is any prose the model wrote beside the calls.
    """
    kind: str
    calls: List[Dict[str, Any]]
    text: str


TOOL_PARSE_ANSWER = "answer"
TOOL_PARSE_CALLS = "calls"
TOOL_PARSE_MALFORMED = "malformed"


def tool_scheme_for(llm=None, architecture: Optional[str] = None) -> Optional[str]:
    """
    The tool-call scheme for a model, or None if it has no tool support here.

    Args:
        llm: A loaded llama_cpp.Llama instance.
        architecture (str, optional): A 'general.architecture' string, instead of a model.

    Returns:
        str | None: One of the TOOL_SCHEME_* constants, or None.
    """
    if architecture is None:
        architecture = model_architecture(llm) if llm is not None else ""
    return _SCHEMES.get(architecture, _DEFAULT_SCHEME).get("tools")


def supports_tools(llm) -> bool:
    """True if this model's tool calls can be parsed. A model without it runs with tools disabled."""
    return tool_scheme_for(llm) is not None


# --- ATEM (Muse-Glimmer) -------------------------------------------------------------------------

_ATEM_INVOKE = re.compile(r'<atem:invoke\s+name="(?P<name>[^"]*)"\s*>(?P<body>.*?)</atem:invoke>', re.DOTALL)
_ATEM_PARAM = re.compile(r'<atem:parameter\s+name="(?P<name>[^"]*)"\s*>(?P<value>.*?)</atem:parameter>', re.DOTALL)
# A Harmony header naming a recipient other than the model itself or the user: a tool call.
_HARMONY_TOOL_HEADER = re.compile(r"to=(?!self\b|user\b)[\w.\-]+(?:\.\*)?\s*<\|message\|>")
# Muse-Glimmer's template lists tools as recipients in glob form - '# Valid recipients: "self", "get_datetime.*",
# "user"' - and the model sometimes copies the '.*' into the call itself ('to=delegate.*', name="delegate.*"). It is
# the template's own notation for that tool, so it is accepted. Before this, the call was refused as an unknown tool
# and the model repeated it until the round cap (seen live, 2026-09-25, 64K + q8_0: every round of a turn).
_ATEM_GLOB_SUFFIX = ".*"


def _parse_atem(text: str):
    """
    Calls in Muse-Glimmer output. Parsed from the RAW text: a call is a Harmony message addressed
    to the tool, and the reasoning stripper classifies every such message as deliberation.

    The template states that "the output is not expected to be valid XML and is parsed with
    regular expressions", and that string values are taken as-is, so values are not unescaped.
    A call counts as started if a tool-addressed header or an '<atem:function_calls>' /
    '<atem:invoke' opener appears; if more are started than complete, the output is malformed.

    Returns:
        tuple[list[dict], bool]: (calls, malformed)
    """
    calls = []
    for invoke in _ATEM_INVOKE.finditer(text):
        arguments = {p.group("name"): p.group("value") for p in _ATEM_PARAM.finditer(invoke.group("body"))}
        name = invoke.group("name")
        if name.endswith(_ATEM_GLOB_SUFFIX):
            name = name[:-len(_ATEM_GLOB_SUFFIX)]
        calls.append({"name": name, "arguments": arguments})
    # A closing tag counts too: a model that garbles the opening (seen live from Gemma 4, which
    # wrote a call with no opener at all) must not have its attempt shown as an answer.
    started = max(text.count("<atem:invoke"), text.count("<atem:function_calls>"), text.count("</atem:invoke>"),
                  len(_HARMONY_TOOL_HEADER.findall(text)))
    return calls, started > len(calls)


# --- Qwen 3.6 XML --------------------------------------------------------------------------------

_QWEN_TOOL_CALL = re.compile(r"<tool_call>(?P<body>.*?)</tool_call>", re.DOTALL)
_QWEN_FUNCTION = re.compile(r"^\s*<function=(?P<name>[^>\s]+)>(?P<body>.*?)</function>\s*$", re.DOTALL)
_QWEN_PARAM = re.compile(r"<parameter=(?P<name>[^>\s]+)>(?P<value>.*?)</parameter>", re.DOTALL)


def _qwen_value(raw: str) -> str:
    """A Qwen parameter value: the template writes it between newlines, so remove exactly one each side."""
    if raw.startswith("\n"):
        raw = raw[1:]
    if raw.endswith("\n"):
        raw = raw[:-1]
    return raw


def _parse_qwen_xml(text: str):
    """
    Calls in Qwen 3.6 output, parsed from the REPLY part only - a call drafted inside '<think>' is
    deliberation, not a call. Each '<tool_call>' holds one '<function=NAME>' block. Qwen models are
    also trained on the older Hermes form, a JSON object inside '<tool_call>', so that is accepted
    as a fallback rather than being reported as malformed.

    Returns:
        tuple[list[dict], bool]: (calls, malformed)
    """
    calls, malformed = [], False
    for block in _QWEN_TOOL_CALL.finditer(text):
        body = block.group("body")
        function = _QWEN_FUNCTION.match(body)
        if function is not None:
            arguments = {p.group("name"): _qwen_value(p.group("value"))
                         for p in _QWEN_PARAM.finditer(function.group("body"))}
            calls.append({"name": function.group("name"), "arguments": arguments})
            continue
        try:
            hermes = json.loads(body)
            calls.append({"name": hermes["name"], "arguments": dict(hermes.get("arguments") or {})})
        except (ValueError, KeyError, TypeError, AttributeError):
            malformed = True
    complete = len(_QWEN_TOOL_CALL.findall(text))
    if text.count("<tool_call>") > complete or text.count("</tool_call>") > complete:
        malformed = True
    return calls, malformed


# --- Gemma 4 -------------------------------------------------------------------------------------

_GEMMA_TOOL_CALL = re.compile(r"<\|tool_call>call:(?P<name>[\w.\-]+)(?P<body>\{.*?\})<tool_call\|>", re.DOTALL)
_GEMMA_STRING = '<|"|>'


class _GemmaValueParser:
    """
    Parses Gemma 4's argument serialisation, which is JSON-like but NOT JSON:

        {days:14,term:<|"|>Q1<|"|>,tags:[<|"|>a<|"|>,<|"|>b<|"|>],nested:{on:true}}

    Keys are bare, strings are wrapped in the '<|"|>' token (so they may contain any character,
    including quotes and commas, with no escaping), and numbers, booleans and null are bare. This
    mirrors the template's own serialiser. Recursive descent over the text; raises ValueError on
    anything it does not recognise, which the caller reports as malformed.
    """

    _BARE_END = ",}]:"

    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def parse(self):
        value = self._value()
        if self.pos != len(self.text):
            raise ValueError(f"trailing text at {self.pos}")
        return value

    def _peek(self, token: str) -> bool:
        return self.text.startswith(token, self.pos)

    def _expect(self, token: str):
        if not self._peek(token):
            raise ValueError(f"expected {token!r} at {self.pos}")
        self.pos += len(token)

    def _value(self):
        if self._peek(_GEMMA_STRING):
            self.pos += len(_GEMMA_STRING)
            end = self.text.find(_GEMMA_STRING, self.pos)
            if end < 0:
                raise ValueError("unterminated string")
            value, self.pos = self.text[self.pos:end], end + len(_GEMMA_STRING)
            return value
        if self._peek("{"):
            return self._object()
        if self._peek("["):
            return self._array()
        return self._bare()

    def _object(self) -> Dict[str, Any]:
        self._expect("{")
        result = {}
        while not self._peek("}"):
            key = self._bare_token()
            self._expect(":")
            result[key] = self._value()
            if not self._peek("}"):
                self._expect(",")
        self._expect("}")
        return result

    def _array(self) -> List[Any]:
        self._expect("[")
        result = []
        while not self._peek("]"):
            result.append(self._value())
            if not self._peek("]"):
                self._expect(",")
        self._expect("]")
        return result

    def _bare_token(self) -> str:
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] not in self._BARE_END:
            self.pos += 1
        token = self.text[start:self.pos].strip()
        if not token:
            raise ValueError(f"empty token at {start}")
        return token

    def _bare(self):
        token = self._bare_token()
        if token in ("true", "false"):
            return token == "true"
        if token == "null":
            return None
        try:
            return int(token)
        except ValueError:
            return float(token)          # raises ValueError for anything that is not a number


def _parse_gemma(text: str):
    """
    Calls in Gemma 4 output, parsed from the REPLY part only (outside the thought channel). Each
    call is one '<|tool_call>call:NAME{...}<tool_call|>' block; several may sit side by side.

    Returns:
        tuple[list[dict], bool]: (calls, malformed)
    """
    calls, malformed = [], False
    for block in _GEMMA_TOOL_CALL.finditer(text):
        try:
            arguments = _GemmaValueParser(block.group("body")).parse()
            if not isinstance(arguments, dict):
                raise ValueError("arguments are not an object")
            calls.append({"name": block.group("name"), "arguments": arguments})
        except ValueError:
            malformed = True
    # An orphaned closer is malformed too. Captured live (CS-21): with reasoning on, Gemma 4 wrote
    # 'calculator{expression:<|"|>...<|"|>}<tool_call|>' with no '<|tool_call>call:' opener.
    complete = len(_GEMMA_TOOL_CALL.findall(text))
    if text.count("<|tool_call>") > complete or text.count("<tool_call|>") > complete:
        malformed = True
    return calls, malformed


# --- Shared --------------------------------------------------------------------------------------

_TOOL_SYNTAX = {
    TOOL_SCHEME_QWEN_XML: re.compile(r"<tool_call>.*?(?:</tool_call>|$)", re.DOTALL),
    TOOL_SCHEME_GEMMA: re.compile(r"<\|tool_call>.*?(?:<tool_call\|>|$)", re.DOTALL),
}


def _coerce_arguments(arguments: Dict[str, Any], schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Converts argument values to the types the tool's JSON schema declares.

    ATEM and Qwen deliver every value as a string ('14'); Gemma delivers bare numbers as numbers
    but a model may still quote one. Coercing here means a tool always receives the same types
    whichever model called it. A value that will not convert is left as it is, for the tool's own
    validation to reject with a message the model can act on - parsing never fails on a type.

    Args:
        arguments (dict): The parsed arguments.
        schema (dict, optional): The tool's 'parameters' JSON schema.

    Returns:
        dict: The arguments, coerced where the schema says how.
    """
    properties = (schema or {}).get("properties") or {}
    coerced = {}
    for key, value in arguments.items():
        declared = (properties.get(key) or {}).get("type")
        try:
            if declared == "integer" and isinstance(value, str):
                value = int(value.strip())
            elif declared == "number" and isinstance(value, str):
                value = float(value.strip())
            elif declared == "boolean" and isinstance(value, str) and value.strip().lower() in ("true", "false"):
                value = value.strip().lower() == "true"
            elif declared in ("object", "array") and isinstance(value, str):
                value = json.loads(value)
            elif declared == "string" and not isinstance(value, str):
                value = json.dumps(value)   # 14 -> '14', True -> 'true', {..} -> JSON
        except ValueError:
            pass
        coerced[key] = value
    return coerced


def _resolve_name(name: str, schemas: Dict[str, Any]) -> str:
    """
    Maps a called name onto an offered tool. Muse-Glimmer's template shows namespaced calls
    ('tool.function') as the general form, so if the full name is not offered but its last
    dotted part is, the call is taken as meaning that. Anything else is returned unchanged, and
    the caller refuses it as a tool that was never offered.
    """
    if name in schemas or "." not in name:
        return name
    tail = name.rsplit(".", 1)[1]
    return tail if tail in schemas else name


def parse_tool_calls(text: str, llm=None, tools: Optional[List[Dict[str, Any]]] = None,
                     thinking: bool = False, architecture: Optional[str] = None) -> ToolParse:
    """
    Splits one raw generation into tool calls or an answer.

    Must be given the RAW text (StreamBase.generate_raw), never the output of strip_reasoning():
    for Muse-Glimmer that has already discarded the call.

    Where the calls are looked for depends on the scheme. Muse-Glimmer's calls are separate
    Harmony messages, so the whole text is searched. Qwen 3.6 and Gemma 4 put calls in the reply,
    after any reasoning, so only the reply is searched - a call the model merely drafted while
    thinking is not a call.

    Unknown tool names are NOT rejected here. A well-formed call to a tool that was never offered
    parses normally; refusing it is the caller's job, because only the caller knows what this
    session is allowed to run.

    Args:
        text (str): The raw generated text.
        llm: A loaded llama_cpp.Llama instance, used to pick the schemes.
        tools (list[dict], optional): The tool definitions that were offered, in OpenAI function
            form. Used to coerce argument types; without them values are left as parsed.
        thinking (bool): Whether reasoning was enabled for this generation (see strip_reasoning).
        architecture (str, optional): A 'general.architecture' string, instead of a model - for
            testing without one loaded.

    Returns:
        ToolParse: kind 'answer', 'calls' or 'malformed'.
    """
    text = text or ""
    if architecture is None:
        architecture = model_architecture(llm) if llm is not None else ""
    scheme_entry = _SCHEMES.get(architecture, _DEFAULT_SCHEME)
    reasoning_scheme, tool_scheme = scheme_entry["scheme"], scheme_entry.get("tools")
    thinking = bool(thinking) and bool(scheme_entry["think_on"])

    if tool_scheme == TOOL_SCHEME_ATEM:
        calls, malformed = _parse_atem(text)
        # Harmony's answer is what is addressed to the user; call messages are not, so they are
        # already excluded from it.
        prose = strip_reasoning(text, scheme=reasoning_scheme, thinking=thinking)
    elif tool_scheme in (TOOL_SCHEME_QWEN_XML, TOOL_SCHEME_GEMMA):
        reply = strip_reasoning(text, scheme=reasoning_scheme, thinking=thinking)
        parser = _parse_qwen_xml if tool_scheme == TOOL_SCHEME_QWEN_XML else _parse_gemma
        calls, malformed = parser(reply)
        prose = _TOOL_SYNTAX[tool_scheme].sub("", reply).strip()
    else:
        # No tool protocol for this model: whatever it wrote is an answer.
        return ToolParse(TOOL_PARSE_ANSWER, [], strip_reasoning(text, scheme=reasoning_scheme, thinking=thinking))

    if malformed:
        return ToolParse(TOOL_PARSE_MALFORMED, [], "")
    if not calls:
        return ToolParse(TOOL_PARSE_ANSWER, [], prose)

    schemas = {t["function"]["name"]: t["function"].get("parameters") for t in (tools or [])}
    resolved = []
    for call in calls:
        name = _resolve_name(call["name"], schemas)
        resolved.append({"name": name, "arguments": _coerce_arguments(call["arguments"], schemas.get(name))})
    return ToolParse(TOOL_PARSE_CALLS, resolved, prose)


# --------------------------------------------------------------------------------------------------
# The formatter
# --------------------------------------------------------------------------------------------------

class ChatTemplateFormatter:
    """
    Renders conversations through a GGUF's own embedded chat template, with template variables
    that can be changed between calls.

    llama-cpp-python builds one 'Jinja2ChatFormatter' per model at load time and freezes its
    behaviour; there is no way to vary a template variable per request through the public API.
    This wrapper keeps the same rendering machinery but reads its extra variables from
    'self.template_kwargs' at render time, so flipping reasoning on or off is a matter of
    reassigning an attribute rather than reloading the model.

    Attributes:
        template_kwargs (dict): Extra variables passed to the jinja render on every call.
        thinking (bool | None): Whether reasoning is on, as last set by set_thinking() or
                                install_chat_handler(); None until one of them has run.
    """

    # Class-level default, so a formatter built directly (e.g. for token counting) has the attribute.
    thinking: Optional[bool] = None

    def __init__(self, llm, add_generation_prompt: bool = True,
                 template_kwargs: Optional[Dict[str, Any]] = None):
        """
        Builds a formatter from a loaded model's embedded chat template.

        Args:
            llm: A loaded llama_cpp.Llama instance.
            add_generation_prompt (bool): Whether to append the assistant-turn opener. True for
                                          generation; False when measuring token counts, where
                                          the trailing opener is noise.
            template_kwargs (dict, optional): Initial template variables.

        Raises:
            ValueError: If the GGUF carries no chat template, which leaves nothing to render.
        """
        # Deferred deliberately - see the 'Import ordering' note in the module docstring.
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        metadata = getattr(llm, "metadata", None) or {}
        template = metadata.get("tokenizer.chat_template")
        if not template:
            raise ValueError(
                f"The GGUF at [{getattr(llm, 'model_path', '?')}] has no embedded chat template "
                f"('tokenizer.chat_template'), so its prompt format cannot be determined. Pass an "
                f"explicit 'chat_format' to Llama() for this model."
            )

        # Mirror how llama-cpp-python resolves the BOS/EOS strings: ask the model for the text of
        # the token ids it reports, treating -1 (the 'unset' sentinel) as an empty string.
        bos_id = llm.token_bos()
        eos_id = llm.token_eos()
        bos_token = llm._model.token_get_text(bos_id) if bos_id != -1 else ""
        eos_token = llm._model.token_get_text(eos_id) if eos_id != -1 else ""

        self.template_kwargs: Dict[str, Any] = dict(template_kwargs or {})
        self._eos_token = eos_token
        self._formatter = Jinja2ChatFormatter(
            template=template,
            eos_token=eos_token,
            bos_token=bos_token,
            add_generation_prompt=add_generation_prompt,
            stop_token_ids=[eos_id] if eos_id != -1 else None,
        )

    def __call__(self, *, messages: List[Dict[str, Any]], **kwargs: Any):
        """
        Renders a conversation.

        Args:
            messages (list[dict]): The conversation, in OpenAI role/content form.
            **kwargs: Passed through to the underlying formatter. Anything set here wins over
                      'self.template_kwargs', so a caller can still override per call.

        Returns:
            ChatFormatterResponse: Carrying the rendered '.prompt' and its stop criteria.
        """
        merged = dict(self.template_kwargs)
        merged.update(kwargs)
        return self._formatter(messages=messages, **merged)

    def render(self, messages: List[Dict[str, Any]], **kwargs: Any) -> str:
        """
        Renders a conversation and returns the prompt text alone.

        Args:
            messages (list[dict]): The conversation, in OpenAI role/content form.
            **kwargs: Extra template variables for this call only.

        Returns:
            str: The rendered prompt.
        """
        return self(messages=messages, **kwargs).prompt

    def to_chat_handler(self) -> Callable:
        """
        Wraps this formatter as a chat-completion handler suitable for Llama(chat_handler=...).

        Returns:
            Callable: The handler, which llama-cpp-python will call in place of its own.
        """
        from llama_cpp.llama_chat_format import chat_formatter_to_chat_completion_handler
        return chat_formatter_to_chat_completion_handler(self)


# --------------------------------------------------------------------------------------------------
# Installing a handler on a model
# --------------------------------------------------------------------------------------------------

# Attribute names used to cache our objects on the Llama instance itself. Stashing them there
# keeps the lifetime tied to the model - no module-level registry to leak or to go stale when a
# model is reloaded.
_HANDLER_FORMATTER_ATTR = "_amadeo_chat_formatter"
_COUNT_FORMATTER_ATTR = "_amadeo_count_formatter"
_COUNT_BASELINE_ATTR = "_amadeo_count_baselines"


def install_chat_handler(llm, thinking: bool = False):
    """
    Installs a toggleable chat handler on a loaded model.

    After this call 'create_chat_completion()' renders through the GGUF's own template with our
    template variables applied, and 'set_thinking()' can change those variables at any point
    without touching the model.

    Args:
        llm: A loaded llama_cpp.Llama instance.
        thinking (bool): Whether reasoning starts enabled. Defaults to False, which is what a
                         conversational pipeline wants - deliberation is latency and context
                         spent on text that is then discarded.

    Returns:
        ChatTemplateFormatter: The installed formatter, for callers that want to poke at it.

    Raises:
        ValueError: If the GGUF carries no embedded chat template, or if the installed
                    llama-cpp-python is too old to forward template variables - in which case
                    reasoning could not be suppressed and the caller deserves to be told so
                    rather than silently getting a model that reasons anyway.
    """
    if scheme_for(llm)["think_on"] and not template_kwargs_supported():
        raise ValueError(
            "This llama-cpp-python does not forward chat-template variables to the template "
            "(0.3.9 accepts them and drops them on the floor; 0.3.35 does not), so reasoning "
            "cannot be suppressed for this model. Upgrade llama-cpp-python."
        )

    formatter = ChatTemplateFormatter(llm, add_generation_prompt=True)
    scheme = scheme_for(llm)
    formatter.template_kwargs = dict(scheme["think_on"] if thinking else scheme["think_off"])
    formatter.thinking = bool(thinking)

    setattr(llm, _HANDLER_FORMATTER_ATTR, formatter)
    llm.chat_handler = formatter.to_chat_handler()
    render_control_protocol_tags(llm)
    return formatter


# Attribute set on a model whose 'detokenize' has been wrapped by render_control_protocol_tags(), so a second
# install_chat_handler() on the same model does not wrap the wrapper.
_TAG_DETOKENIZE_ATTR = "_amadeo_tag_detokenize"

# The protocol delimiters that must reach our parsers as text, keyed by reasoning scheme AND by tool scheme (a model
# contributes the tags of both of its schemes). Only Qwen's are at risk: Gemma's and Harmony's are not control tokens in
# any GGUF we have. '<function=' / '<parameter=' are not listed because they are ordinary multi-token text in every
# Qwen vocabulary; only the single-token wrappers can be control tokens.
_PROTOCOL_TAGS: Dict[str, Tuple[str, ...]] = {
    SCHEME_QWEN: ("<think>", "</think>"),
    TOOL_SCHEME_QWEN_XML: ("<tool_call>", "</tool_call>"),
}


def _is_control_token(llm, token_id: int) -> bool:
    """
    Reports whether a vocabulary entry is a CONTROL token, which llama-cpp-python drops when detokenizing.

    Separate from render_control_protocol_tags() so the check can be replaced in tests without a real model.

    Args:
        llm: A loaded llama_cpp.Llama instance.
        token_id (int): The token to look up.

    Returns:
        bool: True if the token carries LLAMA_TOKEN_ATTR_CONTROL.
    """
    import llama_cpp   # local import: see 'Import ordering' in the module docstring
    vocab = llama_cpp.llama_model_get_vocab(llm.model)
    return bool(llama_cpp.llama_vocab_get_attr(vocab, token_id) & llama_cpp.LLAMA_TOKEN_ATTR_CONTROL)


def control_protocol_tag_ids(llm) -> List[int]:
    """
    Finds the model's reasoning and tool-call delimiters that are single CONTROL tokens.

    Args:
        llm: A loaded llama_cpp.Llama instance.

    Returns:
        list[int]: The ids of those delimiters; empty for every model whose delimiters already come out as text.
    """
    scheme = scheme_for(llm)
    tags = _PROTOCOL_TAGS.get(scheme["scheme"], ()) + _PROTOCOL_TAGS.get(scheme.get("tools"), ())
    ids = []
    for tag in tags:
        tokens = llm.tokenize(tag.encode("utf-8"), add_bos=False, special=True)
        if len(tokens) == 1 and _is_control_token(llm, tokens[0]):
            ids.append(tokens[0])
    return ids


def render_control_protocol_tags(llm) -> bool:
    """
    Makes the model's reasoning and tool-call delimiters appear in generated text even when its GGUF marks them as
    CONTROL tokens.

    Qwen 4's GGUFs (CS-32) flag '<think>' / '</think>' and '<tool_call>' / '</tool_call>' as control tokens, where
    Qwen 3.x had them as ordinary user-defined tokens. llama-cpp-python detokenizes generated text with special=False,
    which drops control tokens, and offers no switch for it. So the model's '</think>' vanished and the deliberation
    ran straight into the reply ('... x = 0.05.**$0.05**'), leaving split_reasoning() / strip_reasoning() and the
    stream filter nothing to split on. Likewise a tool call came out as a bare '<function=...>' block that
    _parse_qwen_xml() (which matches whole '<tool_call>' blocks) could not see, so the call was shown as the reply.

    This wraps the instance's 'detokenize' (every completion path, streaming included, calls 'self.detokenize') so
    that exactly those delimiter ids are rendered as text; every other token, other control tokens included, is
    detokenized as before. A model with no control-token delimiters is left untouched, so this is a no-op for
    Qwen 3.x, Gemma 4 and Muse Glimmer. Safe to call more than once.

    Args:
        llm: A loaded llama_cpp.Llama instance.

    Returns:
        bool: True if the model's 'detokenize' is (now or already) wrapped, False if it needed no change.
    """
    if getattr(llm, _TAG_DETOKENIZE_ATTR, False):
        return True
    tag_ids = set(control_protocol_tag_ids(llm))
    if not tag_ids:
        return False

    original = llm.detokenize

    def detokenize(tokens, prev_tokens=None, special: bool = False) -> bytes:
        """llama_cpp.Llama.detokenize, but with the protocol delimiters in 'tag_ids' always rendered as text."""
        if special or not any(t in tag_ids for t in tokens):
            return original(tokens, prev_tokens=prev_tokens, special=special)
        # Detokenize in runs, so ordinary tokens keep the default handling and only the delimiters are forced out.
        out, run = b"", []
        prev = list(prev_tokens) if prev_tokens else []
        for token in tokens:
            if token in tag_ids:
                if run:
                    out += original(run, prev_tokens=prev or None, special=False)
                    prev = prev + run          # a new list: a list already handed to 'original' is never mutated
                    run = []
                out += original([token], prev_tokens=prev or None, special=True)
                prev = prev + [token]
            else:
                run.append(token)
        if run:
            out += original(run, prev_tokens=prev or None, special=False)
        return out

    llm.detokenize = detokenize
    setattr(llm, _TAG_DETOKENIZE_ATTR, True)
    return True


def set_thinking(llm, thinking: bool, effort: Optional[str] = None) -> bool:
    """
    Turns reasoning on or off for subsequent generations, optionally at a given effort.

    The effort only applies when reasoning is on: with it off the model does not deliberate, and
    Qwen 3.8's template ignores 'reasoning_effort' entirely. On a model without an effort variable
    (see supports_effort()) the effort is validated and then ignored.

    Args:
        llm: A loaded llama_cpp.Llama instance that has been through install_chat_handler().
        thinking (bool): True to let the model deliberate, False to suppress it.
        effort (str, optional): One of EFFORT_LEVELS (or an alias normalize_effort() accepts);
            None leaves the template's own default, which for every supporting model is 'high'.

    Returns:
        bool: True if the setting was applied, False if no handler was installed (in which case
              the model's reasoning behaviour is whatever its template defaults to).

    Raises:
        ValueError: If 'effort' is not a known level.
    """
    extra = effort_kwargs(llm, effort) if thinking else {}   # validates 'effort' even when unused below
    formatter = getattr(llm, _HANDLER_FORMATTER_ATTR, None)
    if formatter is None:
        return False

    scheme = scheme_for(llm)
    kwargs = dict(scheme["think_on"] if thinking else scheme["think_off"])
    kwargs.update(extra)
    formatter.template_kwargs = kwargs
    # Recorded separately because the kwargs alone cannot always say: Muse Glimmer at 'low' effort
    # renders exactly as it does with reasoning off.
    formatter.thinking = bool(thinking)
    return True


def supports_thinking(llm) -> bool:
    """
    Reports whether this model has a reasoning mode we know how to control.

    Useful for deciding whether to advertise a reasoning toggle in a help listing.

    Args:
        llm: A loaded llama_cpp.Llama instance.

    Returns:
        bool: True if the architecture maps to a known set of reasoning template variables.
    """
    return bool(scheme_for(llm)["think_on"])


def thinking_enabled(llm) -> bool:
    """
    Reports whether reasoning is currently switched on for this model's installed handler.

    Args:
        llm: A loaded llama_cpp.Llama instance.

    Returns:
        bool: True if a handler is installed and currently carries the model's 'reasoning on'
              template variables; False otherwise, including when no handler is installed.
    """
    formatter = getattr(llm, _HANDLER_FORMATTER_ATTR, None)
    think_on = scheme_for(llm)["think_on"]
    if not think_on or formatter is None:
        return False
    # set_thinking() and install_chat_handler() record the flag; an effort setting means the kwargs
    # no longer equal 'think_on' exactly, so comparing them is only the fallback for a formatter
    # configured by hand.
    flag = getattr(formatter, "thinking", None)
    if flag is not None:
        return bool(flag)
    return all(formatter.template_kwargs.get(k) == v for k, v in think_on.items())


def split_stops(llm, stops: List[str]):
    """
    Divides stop strings into those llama.cpp should enforce and those that must only apply to the answer.

    role_play.py and RolePlayStream.py stop generation on conversational markers - 'User:', 'Assistant:' and the
    player's name followed by a colon - to stop a model speaking for the user. Handed to llama.cpp, those fire on the
    RAW output, reasoning included, and a model's reasoning notes are exactly where such markers appear: measured on
    the RTX 5090, 'User:' turned up inside Gemma 4's or Qwen 3.6's deliberation in 5 of 6 reasoning runs, and never in
    an answer. Each hit cut the deliberation short before any answer existed, and the turn came back empty.

    For a model with a reasoning mode the conversational stops are therefore withheld from llama.cpp and applied to
    the answer after the reasoning is stripped (see 'truncate_at_stops' and ReasoningStreamFilter). Control-token
    stops ('<|im_end|>', '[INST]' and the architecture's own end-of-turn markers) stay with llama.cpp: they never occur
    inside reasoning, and they are what properly ends a turn. A model with no reasoning mode keeps every stop in
    llama.cpp, exactly as before.

    Args:
        llm: A loaded llama_cpp.Llama instance.
        stops (list[str]): Every stop string the caller wants.

    Returns:
        tuple[list[str], list[str]]: (stops for llama.cpp, stops to apply to the stripped answer).
    """
    if not supports_thinking(llm):
        return list(stops), []
    conversational = [s for s in stops if s.rstrip().endswith(":") and not s.startswith(("<", "["))]
    return [s for s in stops if s not in conversational], conversational


def truncate_at_stops(text: str, stops: List[str]) -> str:
    """
    Cuts text at the earliest occurrence of any stop string, as llama.cpp would have.

    Args:
        text (str): The (already reasoning-stripped) answer.
        stops (list[str]): The answer-only stops from split_stops().

    Returns:
        str: The text up to, not including, the first stop found; unchanged if none occurs.
    """
    positions = [text.find(s) for s in stops if s and s in text]
    return text[:min(positions)].rstrip() if positions else text


class ReasoningStreamFilter:
    """
    Hides a model's deliberation from a live token stream, releasing only the answer.

    'strip_reasoning()' cleans a finished response, but a streaming caller has already printed
    each chunk by then. That matters for models whose reasoning cannot be switched off: Muse
    Glimmer's only control is a 'Reasoning strength' instruction line, and even at 'low' it
    deliberates on its 'to=self' channel before every reply - so a streamed session would show
    that deliberation live on every turn, suppression notwithstanding.

    The approach is deliberately generic rather than a per-scheme state machine: re-clean the
    whole buffer on every chunk with 'strip_reasoning()' and release whatever the cleaned text has
    gained since last time. Two details keep that honest:
      - A trailing fragment that could be the start of a control tag ('<|sta') is held back
        until it resolves, so a half-arrived marker is never printed and then 'unprinted'.
      - If cleaning ever rewrites text that has already been released, the filter stops
        releasing rather than print something garbled. It cannot take back what is on screen.

    When reasoning was deliberately enabled the caller asked to see it, so the filter shows it - but as
    readable text, via split_reasoning(): the deliberation with its protocol markers ('<|channel>',
    '</think>', ' to=user<|message|>') removed, then a blank line, then the reply. The same hold-back and
    never-rewrite rules apply as in suppressed mode.

    Answer stops are the filter's second job. Once the answer (never the reasoning) contains one,
    'finished' becomes True and nothing past the stop is released; the caller should then stop
    consuming the stream, which ends generation exactly as a llama.cpp stop string would have.
    """

    # Longer than any control token these schemes use; a held-back tail beyond this is prose.
    _MAX_TAG_LENGTH = 16

    def __init__(self, llm, thinking: Optional[bool] = None, answer_stops: Optional[List[str]] = None,
                 answer_separator: str = "\n\n"):
        """
        Args:
            llm: The loaded llama_cpp.Llama instance generating the stream.
            thinking (bool, optional): Whether reasoning was enabled for this generation. Pass it
                explicitly where the model is shared between threads; otherwise it is read from
                the installed handler.
            answer_stops (list[str], optional): Stops to enforce on the answer only - the second
                value returned by split_stops().
            answer_separator (str): What separates the deliberation from the reply on a '!reason' turn.
        """
        self._llm = llm
        self._thinking = thinking_enabled(llm) if thinking is None else bool(thinking)
        if not supports_thinking(llm):
            self._thinking = False       # '!reason' on an ordinary model is an ordinary turn
        self._separator = answer_separator
        self._answer_stops = [s for s in (answer_stops or []) if s]
        self.finished = False
        self._raw = ""
        self._released = ""
        self._halted = False

    def feed(self, chunk: str) -> str:
        """
        Accepts the next chunk of the stream.

        Args:
            chunk (str): Newly generated text.

        Returns:
            str: The text that is now safe to display; possibly ''.
        """
        if self.finished:
            return ""
        self._raw += chunk
        stable = self._stable_prefix()
        if self._thinking:
            return self._release(self._reasoning_view(stable))

        cleaned = strip_reasoning(stable, self._llm, thinking=False)
        if self._answer_stops:
            truncated = truncate_at_stops(cleaned, self._answer_stops)
            if truncated != cleaned:
                self.finished = True
                return self._release(truncated)
            cleaned = self._hold_stop_prefix(cleaned)
        return self._release(cleaned)

    def flush(self) -> str:
        """
        Ends the stream and releases anything still held back.

        Returns:
            str: The remaining displayable text; possibly ''.
        """
        if self.finished:
            return ""   # everything up to the stop was released in feed()
        if self._thinking:
            return self._release(self._reasoning_view(self._raw, final=True))
        cleaned = strip_reasoning(self._raw, self._llm, thinking=False)
        return self._release(truncate_at_stops(cleaned, self._answer_stops))

    def _stable_prefix(self) -> str:
        """
        The raw text minus any tail still too incomplete to classify.

        A half-arrived control tag ('<|sta') is held back, and so is a Harmony message header still in progress:
        until its '<|message|>' lands it does not look like a header - ' to=self' on its own reads as prose. That
        means everything from the last '<|start|>' with no '<|message|>' after it, and, at the very beginning of the
        stream (where the prompt has already supplied '<|start|>assistant'), anything that is or could become ' to=...'.

        Returns:
            str: The part of the raw text that is safe to interpret.
        """
        stable = self._raw
        cut = stable.rfind("<")
        if cut != -1:
            tail = stable[cut:]
            if ">" not in tail and len(tail) < self._MAX_TAG_LENGTH:
                stable = stable[:cut]
        if scheme_for(self._llm)["scheme"] == SCHEME_HARMONY:
            start = stable.rfind("<|start|>")
            if start != -1 and "<|message|>" not in stable[start:]:
                stable = stable[:start]
            head = stable.lstrip()
            if "<|message|>" not in stable and ("to=".startswith(head) or head.startswith("to=")):
                stable = ""
            # The same at the start of a message body, where a header can arrive stacked on the one just completed
            # (' to=user<|message|>to=us...'; see _harmony_messages). Held until it either completes or turns out to
            # be prose.
            body_at = stable.rfind("<|message|>")
            if body_at != -1:
                body_at += len("<|message|>")
                body = stable[body_at:].lstrip()
                if body and ("to=".startswith(body) or (body.startswith("to=") and "<|message|>" not in body)):
                    stable = stable[:body_at]
        return stable

    def _hold_stop_prefix(self, text: str) -> str:
        """Holds back a tail that could be the start of an answer stop ('Kev' of 'Kevin:')."""
        for stop in self._answer_stops:
            for k in range(len(stop) - 1, 0, -1):
                if text.endswith(stop[:k]):
                    return text[:-k]
        return text

    def _reasoning_view(self, text: str, final: bool = False) -> str:
        """
        Renders a '!reason' turn for display: deliberation, separator, reply - markers removed.

        The reply is still watched for the conversational stops that split_stops() withheld from llama.cpp.

        Args:
            text (str): Raw text to render.
            final (bool): True at the end of the stream, when nothing more will arrive to complete a stop.

        Returns:
            str: The display text.
        """
        reasoning, reply = split_reasoning(text, self._llm, thinking=True)
        view = reasoning
        if reply is not None:
            reply = reply.lstrip()
            if self._answer_stops:
                truncated = truncate_at_stops(reply, self._answer_stops)
                if truncated != reply:
                    self.finished = True
                    reply = truncated
                elif not final:
                    reply = self._hold_stop_prefix(reply)
            if reply.strip():
                view = (reasoning + self._separator if reasoning else "") + reply
        return view

    def _release(self, cleaned: str) -> str:
        """Returns the part of 'cleaned' not yet released, or '' if cleaning rewrote history."""
        if self._halted or not cleaned.startswith(self._released):
            self._halted = True
            return ""
        delta = cleaned[len(self._released):]
        self._released = cleaned
        return delta


# --------------------------------------------------------------------------------------------------
# Token counting
# --------------------------------------------------------------------------------------------------

# A short, legal conversation used as the baseline when measuring a single message's cost.
# The content is arbitrary; only the roles matter, since the baseline is subtracted away.
_PROBE_SYSTEM = {"role": "system", "content": "s"}
_PROBE_USER = {"role": "user", "content": "x"}
_PROBE_ASSISTANT = {"role": "assistant", "content": "y"}


def _count_formatter(llm) -> ChatTemplateFormatter:
    """
    Returns (building and caching on first use) the formatter used for token counting.

    This is a separate instance from the generation handler because it must render WITHOUT the
    trailing generation prompt, and because it must not carry reasoning kwargs that would shift
    counts around as the user toggles reasoning mid-conversation.

    Args:
        llm: A loaded llama_cpp.Llama instance.

    Returns:
        ChatTemplateFormatter: The cached counting formatter.
    """
    formatter = getattr(llm, _COUNT_FORMATTER_ATTR, None)
    if formatter is None:
        formatter = ChatTemplateFormatter(llm, add_generation_prompt=False)
        setattr(llm, _COUNT_FORMATTER_ATTR, formatter)
    return formatter


def _tokenize(llm, text: str) -> int:
    """
    Tokenises rendered prompt text the way the model will actually see it.

    Both non-default arguments matter, and the original code passed neither:
      - special=True, or the template's control tokens ('<|im_start|>', '<|start|>') are counted
        as their constituent letters. That inflates every count, and the inflation grows with
        the number of turns - exactly the direction that causes a context overflow.
      - add_bos=False, because the rendered template has already emitted its own BOS token.
        Leaving the default on counts it twice.

    Args:
        llm: A loaded llama_cpp.Llama instance.
        text (str): Rendered prompt text.

    Returns:
        int: The token count.
    """
    return len(llm.tokenize(text.encode("utf-8"), add_bos=False, special=True))


def _render_or_none(formatter: ChatTemplateFormatter, messages: List[Dict[str, Any]]) -> Optional[str]:
    """
    Renders a message list, returning None instead of raising if the template rejects it.

    Templates disagree sharply about what conversation shapes are legal. Mistral-derived ones
    raise 'conversation roles must alternate user/assistant/...' on two consecutive messages of
    the same role; Qwen's raises 'No user query found in messages' on a system-only conversation;
    some reject a system role outright. Probing is therefore trial and error, and a rejection is
    an ordinary answer rather than an error.

    Args:
        formatter (ChatTemplateFormatter): The formatter to render with.
        messages (list[dict]): The conversation to try.

    Returns:
        str | None: The rendered prompt, or None if the template refused this shape.
    """
    try:
        return formatter.render(messages)
    except Exception:
        return None


# Candidate (baseline, suffix-role) probes per role, most preferred first. Every candidate keeps
# user and assistant strictly alternating after an optional leading system message, because that
# is the narrowest rule any of these templates imposes and it is easier to satisfy it everywhere
# than to detect who imposes it.
_PROBE_CANDIDATES: Dict[str, List[List[Dict[str, Any]]]] = {
    "user": [
        [_PROBE_SYSTEM, _PROBE_USER, _PROBE_ASSISTANT],
        [_PROBE_USER, _PROBE_ASSISTANT],
    ],
    "assistant": [
        [_PROBE_SYSTEM, _PROBE_USER],
        [_PROBE_USER],
    ],
}


def count_message_tokens(llm, role: str, content: str) -> int:
    """
    Counts the tokens a single message adds to a conversation.

    Rendering one message on its own would not answer this question: most templates emit a
    preamble (a BOS token, a default system block, a tool-recipient list) that belongs to the
    conversation rather than to any message in it, and Muse Glimmer's preamble alone runs to
    several hundred tokens. Measuring the difference between a baseline conversation and that
    same conversation plus the message cancels the preamble out and leaves the true incremental
    cost, delimiters included.

    A system message is the exception and is measured in absolute terms, because the caller uses
    that figure as the conversation's fixed floor and adds it exactly once, so it has to include
    the surrounding preamble rather than just the message body. It cannot be measured as a delta
    against a conversation with NO system message either: Muse Glimmer substitutes a long default
    persona when none is supplied, so providing one makes the prompt SHORTER and the delta comes
    out negative.

    Accuracy note: appending a message can slightly change how EARLIER messages render - Qwen
    keeps the '<think>' block on assistant turns after the last user query and drops it from
    those before it, so appending a user message rewrites the assistant turn above it by a few
    tokens. That is a small fixed bias, well inside the caller's context buffer, and it is the
    price of keeping to the strict alternation that other templates demand.

    This function does not raise. A token count that explodes is what broke three models in the
    first place, so an unrenderable template degrades to counting the bare content instead.

    Args:
        llm: A loaded llama_cpp.Llama instance.
        role (str): 'system', 'user' or 'assistant'.
        content (str): The message text.

    Returns:
        int: The number of tokens this message contributes.
    """
    formatter = _count_formatter(llm)

    if role == "system":
        # Rendered with one user message alongside it (system-only is rejected by some templates),
        # then that user message's own cost is subtracted back off.
        whole = _render_or_none(formatter, [{"role": "system", "content": content}, _PROBE_USER])
        if whole is not None:
            return max(0, _tokenize(llm, whole) - count_message_tokens(llm, "user",
                                                                       _PROBE_USER["content"]))
        # Some templates refuse a system role entirely; fall back to rendering it as a user turn.
        whole = _render_or_none(formatter, [{"role": "user", "content": content}])
        if whole is not None:
            return _tokenize(llm, whole)
        return _tokenize(llm, content)

    baselines = getattr(llm, _COUNT_BASELINE_ATTR, None)
    if baselines is None:
        baselines = {}
        setattr(llm, _COUNT_BASELINE_ATTR, baselines)

    probe_role = role if role in _PROBE_CANDIDATES else "user"
    for baseline_messages in _PROBE_CANDIDATES[probe_role]:
        full_messages = baseline_messages + [{"role": probe_role, "content": content}]
        full = _render_or_none(formatter, full_messages)
        if full is None:
            continue
        if probe_role not in baselines:
            baseline = _render_or_none(formatter, baseline_messages)
            if baseline is None:
                continue
            baselines[probe_role] = _tokenize(llm, baseline)
        return max(0, _tokenize(llm, full) - baselines[probe_role])

    # Nothing rendered - count the content alone rather than failing the conversation.
    return _tokenize(llm, content)


def format_chat_prompt(llm, messages: List[Dict[str, Any]],
                       add_generation_prompt: bool = True, **template_kwargs: Any) -> str:
    """
    Renders a conversation to the exact prompt string the model expects.

    This is the function 'llama_utils.universal_token_count()' was originally reaching for when
    it called the non-existent 'Llama._format_chat_prompt()'.

    Args:
        llm: A loaded llama_cpp.Llama instance.
        messages (list[dict]): The conversation, in OpenAI role/content form.
        add_generation_prompt (bool): Whether to append the assistant-turn opener.
        **template_kwargs: Extra template variables, e.g. enable_thinking=False.

    Returns:
        str: The rendered prompt.
    """
    if add_generation_prompt:
        formatter = getattr(llm, _HANDLER_FORMATTER_ATTR, None) or ChatTemplateFormatter(
            llm, add_generation_prompt=True)
    else:
        formatter = _count_formatter(llm)
    return formatter.render(messages, **template_kwargs)
