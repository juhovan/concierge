"""Which part of a prompt an engine still has to read.

Engines keep the conversations they served last, so the next turn of a chat
reads only its new messages. Concierge cannot see that cache. It remembers the
prompts it sent last and compares: an estimate, which errs towards "has to
read it all".
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict


def _encoded(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _size(message: object, encoded: str) -> float:
    """Characters to read; a picture counts as a long read whatever its size."""
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type", "text") != "text" for part in content):
        return math.inf
    return len(encoded)


class Prompt:
    """A request's prompt, cut at its message boundaries."""

    def __init__(self, body: dict, model: str) -> None:
        messages = body.get("messages")
        messages = messages if isinstance(messages, list) else [body.get("prompt") or ""]
        # The tools are part of the prompt's start: other tools, other prompt.
        tools = _encoded(body["tools"]) if body.get("tools") else ""
        digest = hashlib.sha256(f"{model}\0{tools}\0".encode())
        self.start_size = len(tools)
        self.digests: list[bytes] = []  # of the prompt up to and including each message
        self.sizes: list[float] = []
        self.replies: list[bool] = []   # whether the message is the assistant's
        for message in messages:
            encoded = _encoded(message)
            # A client may send lone surrogates; they must not fail the request.
            digest.update(encoded.encode(errors="surrogatepass") + b"\0")
            self.digests.append(digest.digest())
            self.sizes.append(_size(message, encoded))
            self.replies.append(isinstance(message, dict) and message.get("role") == "assistant")


class PromptMemory:
    """The prompts one engine read last, one entry per conversation."""

    def __init__(self, conversations: int = 16) -> None:
        self._conversations = conversations
        self._read: OrderedDict[bytes, None] = OrderedDict()

    def remember(self, prompt: Prompt) -> None:
        """The engine has read `prompt`. It replaces the conversation's earlier turn."""
        for digest in prompt.digests:
            self._read.pop(digest, None)
        if prompt.digests:
            self._read[prompt.digests[-1]] = None
        while len(self._read) > self._conversations:
            self._read.popitem(last=False)

    def unread_chars(self, prompt: Prompt) -> float:
        """Characters of `prompt` after the longest part the engine has read."""
        for last in range(len(prompt.digests) - 1, -1, -1):
            if prompt.digests[last] in self._read:
                start = last + 1
                # The answer to that prompt was written by the engine itself.
                if start < len(prompt.replies) and prompt.replies[start]:
                    start += 1
                return sum(prompt.sizes[start:])
        return prompt.start_size + sum(prompt.sizes)
