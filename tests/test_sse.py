from __future__ import annotations

import time

import pytest

from concierge.sse import Accumulator, ClientGone, SSEParser, Streamer, role_only


def test_accumulator_collects_content_reasoning_tools_and_usage():
    accum = Accumulator()
    accum.feed({"choices": [{"delta": {"role": "assistant"}}]})
    accum.feed({"choices": [{"delta": {"reasoning_content": "think "}}]})
    accum.feed({"choices": [{"delta": {"content": "hello"}}]})
    accum.feed({"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]})
    accum.feed({"choices": [{"delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
    assert accum.content == "hello"
    assert accum.reasoning == "think "
    assert accum.tool_calls is True
    assert accum.finish_reason == "tool_calls"
    assert accum.usage == {"prompt_tokens": 3, "completion_tokens": 2}
    # The bare {"index": 0} opener registers the call, so it is now collected
    # (empty name/arguments until the pieces arrive); the non-streaming reply
    # must carry it, not drop it.
    assert accum.assistant_message() == {"role": "assistant", "content": "hello",
                                         "reasoning_content": "think ",
                                         "tool_calls": [{"id": None, "type": "function",
                                                         "function": {"name": "", "arguments": ""}}]}


def test_accumulator_reassembles_streamed_tool_calls():
    # A non-streaming reply is rebuilt from these deltas, so the pieces of a
    # streamed tool call must merge back into one call (abyss streams the name
    # and the argument JSON in separate deltas, and may interleave reasoning).
    accum = Accumulator()
    accum.feed({"choices": [{"delta": {"reasoning_content": "let me call it"}}]})
    accum.feed({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "call_1", "type": "function",
         "function": {"name": "get_weather", "arguments": ""}}]}}]})
    accum.feed({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": "{\"ci"}}]}}]})
    accum.feed({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": "ty\": \"Helsinki\"}"}}]}}]})
    accum.feed({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
    assert accum.tool_calls is True
    assert accum.assistant_message() == {
        "role": "assistant",
        "content": "",
        "reasoning_content": "let me call it",
        "tool_calls": [{"id": "call_1", "type": "function",
                       "function": {"name": "get_weather",
                                    "arguments": "{\"city\": \"Helsinki\"}"}}],
    }


def test_accumulator_merges_parallel_tool_calls_by_index():
    accum = Accumulator()
    accum.feed({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "a", "type": "function", "function": {"name": "read", "arguments": "{\"p\""}}]}}]})
    accum.feed({"choices": [{"delta": {"tool_calls": [
        {"index": 1, "id": "b", "type": "function", "function": {"name": "write", "arguments": "{}"}}]}}]})
    accum.feed({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": ": \"x\"}"}}]}}]})
    calls = accum.collected_tool_calls()
    assert [c["function"]["name"] for c in calls] == ["read", "write"]
    assert calls[0]["function"]["arguments"] == "{\"p\": \"x\"}"
    assert calls[1]["function"]["arguments"] == "{}"


def test_accumulator_legacy_function_call_pieces_append():
    accum = Accumulator()
    accum.feed({"choices": [{"delta": {"function_call": {"name": "get_weather", "arguments": "{\"ci"}}}]})
    accum.feed({"choices": [{"delta": {"function_call": {"arguments": "ty\": \"Oslo\"}"}}}]})
    accum.feed({"choices": [{"delta": {}, "finish_reason": "function_call"}]})
    # A legacy client asks for message.function_call, so the call is rebuilt in
    # that shape — not folded into tool_calls with a synthesized id.
    assert accum.assistant_message() == {
        "role": "assistant",
        "content": "",
        "function_call": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"},
    }
    assert accum.collected_tool_calls() == []


def test_accumulator_tool_call_continuation_without_index_appends():
    # An engine that omits the index on a continuation delta must not start a
    # second call: the piece belongs to the call being written.
    accum = Accumulator()
    accum.feed({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "c1", "type": "function",
         "function": {"name": "get_weather", "arguments": "{\"ci"}}]}}]})
    accum.feed({"choices": [{"delta": {"tool_calls": [
        {"function": {"arguments": "ty\": \"Oslo\"}"}}]}}]})
    calls = accum.collected_tool_calls()
    assert len(calls) == 1
    assert calls[0]["function"]["arguments"] == "{\"city\": \"Oslo\"}"


def test_accumulator_empty_counts_tool_calls():
    # A segment that produced only a tool call is not empty: its partial turn
    # must be replayed on a resume.
    accum = Accumulator()
    assert accum.empty()
    accum.feed({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "c1", "type": "function",
         "function": {"name": "get_weather", "arguments": "{}"}}]}}]})
    assert not accum.empty()


def test_accumulator_without_tool_calls_has_no_tool_calls_key():
    accum = Accumulator()
    accum.feed({"choices": [{"delta": {"content": "hi"}}]})
    assert "tool_calls" not in accum.assistant_message()


def test_role_only():
    assert role_only({"choices": [{"delta": {"role": "assistant"}}]})
    assert role_only({"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]})
    assert not role_only({"choices": [{"delta": {"content": "x"}}]})
    assert not role_only({"choices": [{"delta": {"role": "assistant"}, "finish_reason": "stop"}]})
    assert not role_only({"usage": {"prompt_tokens": 1}})


def test_parser_splits_events_across_reads_and_handles_crlf():
    parser = SSEParser()
    assert parser.feed(b'data: {"a": 1}\n\ndata: {"b"') == [(None, b'{"a": 1}')]
    assert parser.feed(b': 2}\r\n\r\n') == [(None, b'{"b": 2}')]
    assert parser.feed(b"data: [DONE]\n\n") == [(None, b"[DONE]")]


def test_parser_event_name_and_comments():
    parser = SSEParser()
    events = parser.feed(b": keep-alive\n\nevent: ping\ndata: hello\n\n")
    assert events == [(None, None), ("ping", b"hello")]


def test_parser_multiline_data():
    parser = SSEParser()
    assert parser.feed(b"data: one\ndata: two\n\n") == [(None, b"one\ntwo")]


class RecordingResponse:
    def __init__(self) -> None:
        self.writes: list[bytes] = []

    async def write(self, data: bytes) -> None:
        self.writes.append(data)


def test_streamer_writes_sse():
    async def scenario():
        response = RecordingResponse()
        streamer = Streamer(response)
        await streamer.chunk({"id": "x", "choices": []})
        await streamer.comment("keep-alive")
        await streamer.done()
        assert response.writes == [
            b'data: {"id":"x","choices":[]}\n\n',
            b": keep-alive\n\n",
            b"data: [DONE]\n\n",
        ]

    import asyncio
    asyncio.run(scenario())


def test_streamer_raises_client_gone_on_reset():
    class ResetResponse:
        async def write(self, data: bytes) -> None:
            raise ConnectionResetError("peer reset")

    async def scenario():
        with pytest.raises(ClientGone):
            await Streamer(ResetResponse()).chunk({"choices": []})

    import asyncio
    asyncio.run(scenario())


def test_reasoning_is_kept_under_the_name_the_engine_uses():
    for key in ("reasoning_content", "reasoning"):
        accum = Accumulator()
        chunk = {"choices": [{"delta": {key: "think "}}]}
        assert not role_only(chunk)  # a resume must not drop it as an opener
        accum.feed(chunk)
        accum.feed({"choices": [{"delta": {key: "hard"}}]})
        accum.feed({"choices": [{"delta": {"content": "yes"}}]})
        assert accum.assistant_message() == {
            "role": "assistant", "content": "yes", key: "think hard"}


def test_both_reasoning_names_at_once_are_not_doubled():
    accum = Accumulator()
    accum.feed({"choices": [{"delta": {"reasoning_content": "a", "reasoning": "a"}}]})
    assert accum.reasoning == "a"


def test_long_answers_accumulate_in_linear_time():
    accum = Accumulator()
    chunk = {"choices": [{"delta": {"content": "abcd"}}]}
    started = time.process_time()
    for _ in range(300_000):
        accum.feed(chunk)
    assert len(accum.content) == 1_200_000
    assert time.process_time() - started < 5  # about 0.2 s; the old code took 30
