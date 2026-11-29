from __future__ import annotations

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
    assert accum.assistant_message() == {"role": "assistant", "content": "hello",
                                         "reasoning_content": "think "}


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
