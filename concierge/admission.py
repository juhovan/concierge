"""Pure admission decisions for requests and lowest-priority background work.

The scheduler supplies observable state; this module deliberately does no
I/O and does not inspect the running jobs itself. Prompt length is a small,
deterministic proxy when no tokenizer is configured: text characters plus
the requested output cap.
"""

from __future__ import annotations

from collections.abc import Iterable

from .config import (DEFAULT_BG_SHORT_WAIT_SECONDS, DEFAULT_BG_WAIT_BASE_SECONDS,
                     DEFAULT_SHORT_MAX_TOKENS, DEFAULT_SHORT_PROMPT_CHARS)


def can_admit_priority(*, total_slots: int, priority: int,
                       running_priorities: Iterable[int]) -> bool:
    """Whether a job may take a slot under the general priority policy.

    Every admission below p1 leaves one slot unused when the backend has more
    than one slot. If a better-priority job is running, no more than one
    running job may be below that best running priority. p1 retains the ordinary
    in-flight limit and ignores both restrictions.
    """
    running = tuple(running_priorities)
    if len(running) >= total_slots:
        return False
    if priority == 1:
        return True
    reserve = int(total_slots > 1)
    if len(running) >= total_slots - reserve:
        return False
    best_running = min(running, default=priority)
    if best_running < priority:
        return sum(running_priority > best_running
                   for running_priority in running) < 1
    return True


def _text_chars(value: object) -> int:
    """Count text in a chat content value, including multimodal content lists."""
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return _text_chars(value.get("text", value.get("content", "")))
    if isinstance(value, list):
        return sum(_text_chars(part) for part in value)
    return 0


def prompt_char_count(body: dict) -> int:
    """Return the prompt's text size without requiring a tokenizer.

    Chat requests use message content; the legacy completions shape uses its
    string or array ``prompt``. Non-text multimodal parts contribute no chars.
    """
    messages = body.get("messages")
    if isinstance(messages, list):
        return sum(_text_chars(message.get("content", ""))
                   for message in messages if isinstance(message, dict))
    prompt = body.get("prompt")
    if isinstance(prompt, list):
        return sum(_text_chars(part) for part in prompt)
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
    seconds with the default base. The caller separately applies the general
    capacity, reserve, and priority rules.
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
    """Whether the p5 wait threshold permits one background admission.

    General priority capacity is checked separately by ``can_admit_priority``.
    This function retains the p5-specific occupancy, prompt-class and wait
    policy from the original dynamic background admission change.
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
