"""SSE parsing, delta accumulation and client-side SSE writing."""

from __future__ import annotations

import json


class ClientGone(Exception):
    """The downstream client closed the connection."""


class Accumulator:
    """What a completion has produced so far, across preemption segments.

    The pieces stay in lists and are joined when somebody asks. Appending to a
    growing string copies it every time, which took most of a minute of the
    event loop for one answer of 369,000 tokens."""

    def __init__(self) -> None:
        self.tool_calls = False
        self.finish_reason: str | None = None
        self.usage: dict | None = None
        self._content: list[str] = []
        self._reasoning: list[str] = []
        # The field the engine used: `reasoning_content`, or `reasoning` in
        # newer vLLM. The rebuilt message uses the same one.
        self._reasoning_key = "reasoning_content"
        # Streamed tool-call pieces, merged by index (the way a non-streaming
        # reply carries them): index -> {"id", "type", "name", "arguments"},
        # the last two as lists of pieces. Without this a non-streaming client
        # (whose reply is rebuilt in `_final_json`) would get the content but
        # lose every tool call the model made.
        self._calls: dict[int, dict] = {}
        # The legacy `function_call` deltas, kept separately: a legacy client
        # asks for `message.function_call`, so the call is rebuilt in that
        # shape instead of being folded into `tool_calls` (where it would need
        # a synthesized id).
        self._fn_call: dict[str, list[str]] = {"name": [], "arguments": []}

    @property
    def content(self) -> str:
        return "".join(self._content)

    @property
    def reasoning(self) -> str:
        return "".join(self._reasoning)

    def feed(self, chunk: dict) -> None:
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                self._content.append(delta["content"])
            for key in ("reasoning_content", "reasoning"):
                if delta.get(key):
                    self._reasoning_key = key
                    self._reasoning.append(delta[key])
                    break  # an engine that sends both repeats itself
            for tc in delta.get("tool_calls") or []:
                self.tool_calls = True
                self._merge_call(tc)
            if delta.get("function_call"):
                self.tool_calls = True
                # legacy function_call: one call, its name/arguments appended
                # across deltas (no index, no nested "function" wrapper).
                for key, pieces in self._fn_call.items():
                    pieces.append(delta["function_call"].get(key) or "")
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
        if chunk.get("usage"):
            self.usage = chunk["usage"]

    def _merge_call(self, tc: dict) -> None:
        index = tc.get("index")
        if index is None:
            # OpenAI-style streams carry an index; a continuation without one
            # belongs to the call being written, so it appends to the last one
            # instead of starting a new call.
            index = max(self._calls) if self._calls else 0
        cur = self._calls.setdefault(
            index, {"id": None, "type": "function", "name": [], "arguments": []})
        if tc.get("id"):
            cur["id"] = tc["id"]
        if tc.get("type"):
            cur["type"] = tc["type"]
        fn = tc.get("function") or {}
        cur["name"].append(fn.get("name") or "")
        cur["arguments"].append(fn.get("arguments") or "")

    def collected_tool_calls(self) -> list[dict]:
        """The merged tool calls in index order, or [] when none were made."""
        return [{"id": call["id"], "type": call["type"],
                 "function": {"name": "".join(call["name"]),
                              "arguments": "".join(call["arguments"])}}
                for _, call in sorted(self._calls.items())]

    def collected_function_call(self) -> dict | None:
        """The legacy `function_call`, or None when the model made no call that
        way (an emptied name means a stray empty delta, not a call)."""
        fc = {key: "".join(pieces) for key, pieces in self._fn_call.items()}
        return fc if fc["name"] or fc["arguments"] else None

    def tool_names(self) -> list[str]:
        """The names of the tools the model called, one entry per call."""
        names = [call["function"]["name"] for call in self.collected_tool_calls()]
        fc = self.collected_function_call()
        if fc is not None:
            names.append(fc["name"])
        return [name for name in names if name]

    def empty(self) -> bool:
        # A segment that produced only a tool call is not empty: its partial
        # turn must be replayed on a resume.
        return not self._content and not self._reasoning and not self.tool_calls

    def assistant_message(self) -> dict:
        """The answer so far as one message, for a resume or a JSON reply."""
        message = {"role": "assistant", "content": self.content}
        if self._reasoning:
            message[self._reasoning_key] = self.reasoning
        calls = self.collected_tool_calls()
        if calls:
            message["tool_calls"] = calls
        fc = self.collected_function_call()
        if fc:
            message["function_call"] = fc
        return message


def role_only(chunk: dict) -> bool:
    """True for the `{"delta": {"role": "assistant"}}` opener a segment starts with."""
    choices = chunk.get("choices")
    return (bool(choices) and not has_output(chunk)
            and not any(choice.get("finish_reason") for choice in choices))


def has_output(chunk: dict) -> bool:
    """True when the chunk carries generated text or a tool call. Some engines
    open the stream before they read the prompt, so the first chunk alone does
    not mean the first token. `reasoning` is vLLM's name for
    `reasoning_content`."""
    for choice in chunk.get("choices") or []:
        delta = choice.get("delta") or {}
        if any(delta.get(key) for key in
               ("content", "reasoning_content", "reasoning", "tool_calls", "function_call")):
            return True
    return False


class SSEParser:
    """Incremental `text/event-stream` splitter; handles CRLF and comments."""

    def __init__(self) -> None:
        self._buf = b""

    def feed(self, data: bytes) -> list[tuple[str | None, bytes | None]]:
        self._buf += data
        events: list[tuple[str | None, bytes | None]] = []
        while True:
            # Events end at a blank line. Servers use \n; tolerate \r\n.
            match = self._find_end()
            if match is None:
                break
            raw, self._buf = self._buf[:match[0]], self._buf[match[1]:]
            events.append(self._parse(raw))
        return events

    def _find_end(self) -> tuple[int, int] | None:
        for sep in (b"\n\n", b"\r\n\r\n"):
            index = self._buf.find(sep)
            if index != -1:
                return index, index + len(sep)
        return None

    @staticmethod
    def _parse(raw: bytes) -> tuple[str | None, bytes | None]:
        event: str | None = None
        data_lines: list[bytes] = []
        for line in raw.split(b"\n"):
            line = line.rstrip(b"\r")
            if not line or line.startswith(b":"):
                continue
            if line.startswith(b"event:"):
                event = line[6:].strip().decode("utf-8", "replace")
            elif line.startswith(b"data:"):
                data_lines.append(line[5:].lstrip())
        if not data_lines:
            return event, None
        return event, b"\n".join(data_lines)


class Streamer:
    """Writes one client's SSE stream; the single writer for a job."""

    def __init__(self, response) -> None:
        self.response = response

    async def _write(self, data: bytes) -> None:
        try:
            await self.response.write(data)
        except (ConnectionError, BrokenPipeError) as exc:  # aiohttp wraps resets in these
            raise ClientGone from exc

    async def chunk(self, chunk: dict) -> None:
        payload = json.dumps(chunk, separators=(",", ":"), ensure_ascii=False)
        await self._write(b"data: " + payload.encode("utf-8") + b"\n\n")

    async def comment(self, text: str) -> None:
        await self._write(b": " + text.encode("utf-8") + b"\n\n")

    async def done(self) -> None:
        await self._write(b"data: [DONE]\n\n")
