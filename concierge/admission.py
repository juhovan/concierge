"""Pure admission decisions for new lowest-priority (background) requests.

The scheduler supplies observable state; this module deliberately does no
I/O and does not inspect the running jobs itself. Prompt length is a small,
deterministic proxy when no tokenizer is configured: text characters plus
the requested output cap.
"""

from __future__ import annotations

from .config import (DEFAULT_BG_SHORT_WAIT_SECONDS, DEFAULT_BG_WAIT_BASE_SECONDS,
                     DEFAULT_SHORT_MAX_TOKENS, DEFAULT_SHORT_PROMPT_CHARS)


def _text_chars(value: object) -> int:
    """Count text in a chat content value, including multimodal content lists."""
    if isinstance(value, str):
        return len(value)
    if isinstance(value, list):
        total = 0
        for part in value:
            if isinstance(part, dict):
                total += _text_chars(part.get("text", part.get("content", "")))
            else:
                total += _text_chars(part)
        return total
    return 0


def prompt_char_count(body: dict) -> int:
    """Return the prompt's text size without requiring a tokenizer.

    Chat requests use message content; the legacy completions shape uses its
    string ``prompt``. Non-text multimodal parts contribute no characters.
    """
    messages = body.get("messages")
    if isinstance(messages, list):
        return sum(_text_chars(message.get("content", ""))
                   for message in messages if isinstance(message, dict))
    prompt = body.get("prompt")
    return len(prompt) if isinstance(prompt, str) else 0


def request_max_tokens(body: dict) -> int | None:
    value = body.get("max_tokens")
    if not isinstance(value, int) or isinstance(value, bool):
        value = body.get("max_completion_tokens")
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    return value


def prompt_length_class(body: dict, *, short_prompt_chars: int = DEFAULT_SHORT_PROMPT_CHARS,
                        short_max_tokens: int = DEFAULT_SHORT_MAX_TOKENS) -> str:
    """Classify a request as ``short`` or ``long`` from its observable body.

    A small requested output is enough to make a request short: it cannot
    occupy the engine for a long answer even when its input is substantial.
    """
    max_tokens = request_max_tokens(body)
    if (prompt_char_count(body) <= short_prompt_chars
            or (max_tokens is not None and max_tokens <= short_max_tokens)):
        return "short"
    return "long"


def background_wait_threshold(foreground_running: int, *, short: bool = False,
                              wait_base_seconds: float = DEFAULT_BG_WAIT_BASE_SECONDS,
                              short_wait_seconds: float = DEFAULT_BG_SHORT_WAIT_SECONDS) -> float:
    """Seconds a background head must wait for the current foreground load.

    With no foreground work there is no wait. Otherwise the long-prompt
    threshold doubles for each additional foreground job: 30, 60, 120, ...
    seconds with the default base. The caller separately requires a free
    slot, so occupancies at or above capacity can never admit background work.
    """
    if foreground_running <= 0:
        return 0.0
    if short:
        return short_wait_seconds
    return wait_base_seconds * (2 ** max(0, foreground_running - 1))


def should_admit_background(*, total_slots: int, foreground_running: int,
                            background_running: int, wait_seconds: float,
                            prompt_chars: int, max_tokens: int | None = None,
                            wait_base_seconds: float = DEFAULT_BG_WAIT_BASE_SECONDS,
                            short_wait_seconds: float = DEFAULT_BG_SHORT_WAIT_SECONDS,
                            short_prompt_chars: int = DEFAULT_SHORT_PROMPT_CHARS,
                            short_max_tokens: int = DEFAULT_SHORT_MAX_TOKENS) -> bool:
    """Whether one background request may take a currently free slot.

    This is the complete decision function: capacity, foreground/background
    occupancy, wait time and prompt class are its only inputs. At most one
    new background request may coexist with foreground work; with no
    foreground work, ordinary FIFO slot filling is preserved.
    """
    if foreground_running + background_running >= total_slots:
        return False
    if foreground_running > 0 and background_running >= 1:
        return False
    if isinstance(max_tokens, bool):
        max_tokens = None
    short = (prompt_chars <= short_prompt_chars
             or (max_tokens is not None and max_tokens <= short_max_tokens))
    threshold = background_wait_threshold(
        foreground_running, short=short, wait_base_seconds=wait_base_seconds,
        short_wait_seconds=short_wait_seconds)
    return wait_seconds >= threshold
