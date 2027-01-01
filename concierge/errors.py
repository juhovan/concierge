"""OpenAI-style error bodies, and reading a JSON request body."""

from __future__ import annotations

import json

from aiohttp import web


def error_body(message: str, type_: str = "invalid_request_error", code=None) -> dict:
    error = {"message": message, "type": type_}
    if code is not None:
        error["code"] = code
    return {"error": error}


def error_response(status: int, message: str, type_: str = "invalid_request_error") -> web.Response:
    return web.json_response(error_body(message, type_), status=status)


async def json_body(request: web.Request) -> dict | None:
    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return None
    return body if isinstance(body, dict) else None
