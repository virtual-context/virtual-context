"""Budget enforcement must not blind a running tool loop.

Over budget, the last-resort stage used to find nothing to cut except the tool
outputs of the turn in progress, and it cut every one of them to a 400
character head and tail with no way to get the rest back. Text that a later
message repeats is the cheaper cut, and a tool output inside the newest turns
may only be replaced by a stub that can be restored.
"""
from __future__ import annotations

import copy
import logging

import pytest

from virtual_context.proxy.formats import get_format
from virtual_context.proxy.message_filter import enforce_payload_budget

FMT = get_format("openai_responses")
HISTORY = [f"#{i} someone said: " + f"history line {i} " * 12 for i in range(300)]
GUIDE = "\n".join(f"rule {i}: " + f"standing instruction {i} " * 10 for i in range(120))


class _Store:
    def __init__(self):
        self.saved: dict[str, str] = {}

    def store_tool_output(self, ref, conversation_id, tool_name, command, turn, content, original_bytes):
        self.saved[ref] = content


def _user(text):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def _envelope(n, question):
    """A host envelope: the same chat history rides on every user message."""
    return _user("\n".join([f"[conversation info: message_id={n}]", *HISTORY[: 280 + n], question]))


def _read(n, size):
    call = f"call_{n}"
    return [
        {"type": "function_call", "call_id": call, "name": "exec",
         "arguments": '{"cmd":"cat src/file_%d.py"}' % n},
        {"type": "function_call_output", "call_id": call,
         "output": f"# file {n}\n" + f"line of code {n} " * (size // 16)},
    ]


def _body(reads, read_size=8000):
    items = [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "policy"}]},
        _user(GUIDE),
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ready"}]},
    ]
    for n in range(3):
        items += [_envelope(n, f"question {n}"),
                  {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": f"answer {n}"}]}]
    items.append(_envelope(3, "implement the fixes"))
    for n in range(reads):
        items += _read(n, read_size)
    return {"model": "m", "input": items}


def _enforce(body, window, store=None):
    logging.disable(logging.CRITICAL)
    try:
        out, _, _ = enforce_payload_budget(copy.deepcopy(body), FMT, window, store=store, conversation_id="c")
    finally:
        logging.disable(logging.NOTSET)
    return out


def _outputs(body):
    return [item["output"] for item in body["input"] if item.get("type") == "function_call_output"]


def _text(item):
    return item["content"][0]["text"]


@pytest.mark.regression("PROXY-043")
def test_repeated_history_is_cut_before_the_running_turns_tool_outputs():
    body = _body(reads=6)
    total = FMT.estimate_payload_tokens(body)
    out = _enforce(body, int(total * 0.75), store=_Store())

    assert _outputs(out) == _outputs(body), "tool outputs of the running turn were touched"
    newest = [i for i, item in enumerate(body["input"]) if item.get("role") == "user"][-1]
    assert out["input"][newest] == body["input"][newest], "the newest user message was touched"
    assert out["input"][1] == body["input"][1], "text nothing repeats was touched"
    older = [i for i, item in enumerate(body["input"]) if item.get("role") == "user"][1:-1]
    cut = [i for i in older if out["input"][i] != body["input"][i]]
    assert cut and cut == older[: len(cut)], "repeated history is dropped from the oldest message forward"
    for i in cut:
        assert len(_text(out["input"][i])) < len(_text(body["input"][i])) // 4
        assert "repeated in a later message" in _text(out["input"][i])
        assert f"question {older.index(i)}" in _text(out["input"][i]), "the user's own words were lost"


@pytest.mark.regression("PROXY-043")
def test_running_turn_outputs_become_restorable_stubs_and_the_newest_stay_whole():
    body = _body(reads=8, read_size=40000)
    store = _Store()
    out = _enforce(body, int(FMT.estimate_payload_tokens(body) * 0.35), store=store)

    before, after = _outputs(body), _outputs(out)
    assert after[-2:] == before[-2:], "the outputs the model is acting on were cut"
    assert after[0] != before[0], "expected the oldest output of the turn to be reduced"
    for original, sent in zip(before, after):
        if sent == original:
            continue
        assert "chars truncated" not in sent, "head and tail cut leaves nothing to restore"
        assert "vc_restore_tool(ref=" in sent
        ref = sent.split('vc_restore_tool(ref="', 1)[1].split('"', 1)[0]
        assert store.saved[ref] == original


@pytest.mark.regression("PROXY-043")
def test_running_turn_outputs_are_left_whole_when_nothing_can_store_them():
    body = _body(reads=8, read_size=40000)
    out = _enforce(body, int(FMT.estimate_payload_tokens(body) * 0.35), store=None)
    assert _outputs(out) == _outputs(body)
