"""One-time, local model-route checks initiated from the connections panel."""

import re
import secrets
import time
from dataclasses import dataclass

from fastapi.responses import JSONResponse, Response

from .errors import require
from .streaming import encode_event

SAMPLE = "route-check@example.invalid"
PREFIX = "Local Privacy "
PROMPT = re.compile(re.escape(PREFIX) + r"[0-9a-f]{20} " + re.escape(SAMPLE))
TTL = 300
REPLY = "Local Privacy получил запрос из этого чата и скрыл тестовый адрес на устройстве."


@dataclass
class RouteCheck:
    code: str
    deadline: float
    received_at: int | None = None

    @classmethod
    def new(cls):
        return cls(secrets.token_hex(10), time.monotonic() + TTL)

    @property
    def prompt(self):
        return f"{PREFIX}{self.code} {SAMPLE}"

    def verify(self, prompt):
        require(
            self.prompt == prompt and self.received_at is None and time.monotonic() < self.deadline,
            "route_check_inactive",
            409,
        )


def current_prompt(payload, provider):
    """Read only the final user message, ignoring client-supplied context blocks."""
    items = payload.get("input" if provider == "openai" else "messages")
    if provider == "openai" and isinstance(items, str):
        return items.strip()
    if not isinstance(items, list) or not items:
        return None
    last = items[-1]
    if (
        not isinstance(last, dict)
        or last.get("role") != "user"
        or last.get("type", "message") != "message"
    ):
        return None
    parts = last.get("content")
    if isinstance(parts, str):
        return parts.strip()
    if not isinstance(parts, list):
        return None
    user_text = []
    for part in parts:
        if not isinstance(part, dict) or part.get("type") not in {"text", "input_text"}:
            return None
        text = part.get("text")
        if not isinstance(text, str):
            return None
        text = text.strip()
        if any(
            text.startswith(f"<{tag}>") and text.endswith(f"</{tag}>")
            for tag in ("system-reminder", "environment_context")
        ):
            continue
        user_text.append(text)
    return user_text[0] if len(user_text) == 1 else None


def local_reply(provider, model, streamed, identity):
    if provider == "anthropic":
        part = {"type": "text", "text": REPLY}
        message = {
            "id": "msg_" + identity,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [part],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
        if not streamed:
            return JSONResponse(message)
        events = [
            {"type": "message_start", "message": message | {"content": [], "stop_reason": None}},
            {"type": "content_block_start", "index": 0, "content_block": part | {"text": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": REPLY},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 0},
            },
            {"type": "message_stop"},
        ]
    else:
        part = {"type": "output_text", "text": REPLY, "annotations": []}
        item = {
            "type": "message",
            "id": "msg_" + identity,
            "role": "assistant",
            "status": "completed",
            "content": [part],
        }
        message = {
            "id": "resp_" + identity,
            "object": "response",
            "created_at": int(time.time()),
            "status": "completed",
            "model": model,
            "output": [item],
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        }
        if not streamed:
            return JSONResponse(message)
        index = {"item_id": item["id"], "output_index": 0, "content_index": 0}
        events = [
            {
                "type": "response.created",
                "response": message | {"status": "in_progress", "output": []},
            },
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": item | {"status": "in_progress", "content": []},
            },
            {"type": "response.content_part.added", **index, "part": part | {"text": ""}},
            {"type": "response.output_text.delta", **index, "delta": REPLY},
            {"type": "response.output_text.done", **index, "text": REPLY},
            {"type": "response.content_part.done", **index, "part": part},
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.completed", "response": message},
        ]
        for sequence, event in enumerate(events):
            event["sequence_number"] = sequence
    return Response(b"".join(map(encode_event, events)), media_type="text/event-stream")
