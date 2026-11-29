"""SSE parsing, delta accumulation and client-side SSE writing."""

from __future__ import annotations

import json
from dataclasses import dataclass, field


class ClientGone(Exception):
    """The downstream client closed the connection."""


@dataclass
class Accumulator:
    """What a completion has produced so far, across preemption segments."""

    content: str = ""
    reasoning: str = ""
    tool_calls: bool = False
    finish_reason: str | None = None
    usage: dict | None = None

    def feed(self, chunk: dict) -> None:
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            self.content += delta.get("content") or ""
            self.reasoning += delta.get("reasoning_content") or ""
            if delta.get("tool_calls") or delta.get("function_call"):
                self.tool_calls = True
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
        if chunk.get("usage"):
            self.usage = chunk["usage"]

    def empty(self) -> bool:
        return not self.content and not self.reasoning

    def assistant_message(self) -> dict:
        message = {"role": "assistant", "content": self.content}
        if self.reasoning:
            message["reasoning_content"] = self.reasoning
        return message


def role_only(chunk: dict) -> bool:
    """True for the `{"delta": {"role": "assistant"}}` opener a segment starts with."""
    choices = chunk.get("choices")
    if not choices:
        return False
    for choice in choices:
        delta = choice.get("delta") or {}
        if any(delta.get(key) for key in ("content", "reasoning_content", "tool_calls", "function_call")):
            return False
        if choice.get("finish_reason"):
            return False
    return True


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
