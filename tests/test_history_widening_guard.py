"""A widened history is noticed and nothing is deleted.

A request payload is a window onto the conversation, not the conversation.
The durable store is the transcript. When a payload starts at a different
first turn and holds more turns than the last one observed, the proxy
records the new baseline and logs it; the stored turns stay, whatever the
payload's size and whether or not the store can be read at that moment.
"""
from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import logging
from pathlib import Path

import pytest

from virtual_context.types import Message


def _pairs(*texts: str) -> list[Message]:
    """Alternate user/assistant messages from flat texts."""
    return [
        Message(role="user" if i % 2 == 0 else "assistant", content=text)
        for i, text in enumerate(texts)
    ]


def _seed_turns(state, flat_texts: list[str]) -> None:
    """Persist completed turns durably through the completion path."""
    history: list[Message] = []
    for i in range(0, len(flat_texts), 2):
        history.append(Message(role="user", content=flat_texts[i]))
        history.append(Message(role="assistant", content=flat_texts[i + 1]))
        state.engine.persist_completed_turn(list(history))


def _durable_rows(state) -> int:
    conv = state.engine.config.conversation_id
    return int(state.engine._store.read_progress_snapshot(conv).total_ingestible)


def _seeded_state(tmp_path: Path, turns: list[str]):
    from tests.test_handle_prepare_payload import _make_proxy_state

    state = _make_proxy_state(tmp_path)
    conv = state.engine.config.conversation_id
    _seed_turns(state, turns)
    state._ingested_conversations.add(conv)
    state._record_ingestion_watermark(_pairs(*turns[:2]), conv)
    return state, conv


@pytest.mark.regression("BUG-061")
def test_newest_turns_window_keeps_durable_history(tmp_path: Path):
    state, conv = _seeded_state(tmp_path, [
        "first question", "first answer",
        "second question", "second answer",
        "third question", "third answer",
    ])
    try:
        window = _pairs(
            "third question", "third answer",
            "fourth question", "fourth answer",
        )
        state._note_widened_history(window, conv)
        assert _durable_rows(state) == 6
        assert conv in state._ingested_conversations
    finally:
        state.engine.close()


@pytest.mark.regression("BUG-145")
def test_payload_larger_than_the_store_keeps_durable_history(tmp_path: Path, caplog):
    """The one shape that used to purge: a different head and more history."""
    state, conv = _seeded_state(tmp_path, ["first question", "first answer"])
    try:
        wider = _pairs(
            "older prelude question", "older prelude answer",
            "first question", "first answer",
            "second question", "second answer",
        )
        with caplog.at_level(logging.INFO):
            widened = state._note_widened_history(wider, conv)

        assert widened is True
        assert _durable_rows(state) == 2, "stored turns were deleted"
        assert conv in state._ingested_conversations
        assert any("HISTORY_WIDENED" in rec.message for rec in caplog.records)
        # The new head is the baseline, so the same payload is not news twice.
        assert state._note_widened_history(wider, conv) is False
    finally:
        state.engine.close()


@pytest.mark.regression("BUG-144")
def test_unreadable_store_keeps_durable_history(tmp_path: Path, monkeypatch):
    state, conv = _seeded_state(tmp_path, [
        "first question", "first answer",
        "second question", "second answer",
        "third question", "third answer",
    ])
    try:
        raw = state.engine._store._store
        real_read = raw.read_progress_snapshot

        def _lock_timeout(_conversation_id):
            raise RuntimeError("canceling statement due to lock timeout")

        monkeypatch.setattr(raw, "read_progress_snapshot", _lock_timeout)
        state._note_widened_history(
            _pairs("x question", "x answer", "y question", "y answer"), conv,
        )
        monkeypatch.setattr(raw, "read_progress_snapshot", real_read)

        assert _durable_rows(state) == 6
    finally:
        state.engine.close()


@pytest.mark.regression("BUG-145")
def test_no_request_path_can_reach_a_conversation_delete(tmp_path: Path, monkeypatch):
    state, conv = _seeded_state(tmp_path, ["first question", "first answer"])
    try:
        def _refuse(*_args, **_kwargs):
            raise AssertionError("a request payload tried to delete the conversation")

        monkeypatch.setattr(state.engine._store._store, "delete_conversation", _refuse)
        wider = _pairs(
            "older prelude question", "older prelude answer",
            "first question", "first answer",
            "second question", "second answer",
        )
        state.resolve_prepare_state(wider)
        state.ingest_if_needed(wider)
        state.start_ingestion_if_needed(wider)
        assert _durable_rows(state) == 2
    finally:
        state.engine.close()
