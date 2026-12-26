import codecs
import copy

from .errors import GatewayError, require
from .protocols import SEARCH_TOOL, dump, remember_opaque, strict_json
from .vault import TOKEN


class TextRestorer:
    def __init__(self, vault):
        self.vault = vault
        self.buffer = ""
        self.prefixes = {token[:i] for token in vault.bindings for i in range(1, len(token))}
        self.max_prefix = max(map(len, self.prefixes), default=0)

    def feed(self, text, final=False):
        self.buffer += text
        hold = 0
        if not final:
            completed_end = max((m.end() for m in TOKEN.finditer(self.buffer)), default=0)
            for length in range(min(len(self.buffer) - completed_end, self.max_prefix), 0, -1):
                if self.buffer[-length:] in self.prefixes:
                    hold = length
                    break
        ready = self.buffer[:-hold] if hold else self.buffer
        self.buffer = self.buffer[-hold:] if hold else ""
        return self.vault.restore(ready)


async def sse_events(chunks, max_event=1_048_576, max_total=8_388_608):
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    pending = ""
    fields = []
    event_size = 0
    total = 0

    def parse(lines):
        event, data = "", []
        for line in lines:
            if not line or line.startswith(":"):
                continue
            key, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if key == "event":
                event = value
            elif key == "data":
                data.append(value)
        return (event, "\n".join(data)) if data else None

    try:
        async for chunk in chunks:
            total += len(chunk)
            require(total <= max_total, "response_limit", 502)
            pending += decoder.decode(chunk)
            while True:
                positions = [i for i in (pending.find("\n"), pending.find("\r")) if i >= 0]
                if not positions:
                    break
                index = min(positions)
                if pending[index] == "\r" and index == len(pending) - 1:
                    break
                width = 2 if pending[index : index + 2] == "\r\n" else 1
                line, pending = pending[:index], pending[index + width :]
                event_size += len(line)
                require(event_size <= max_event, "event_limit", 502)
                if line:
                    fields.append(line)
                else:
                    parsed = parse(fields)
                    if parsed:
                        yield parsed
                    fields, event_size = [], 0
            require(len(pending) + event_size <= max_event, "event_limit", 502)
        pending += decoder.decode(b"", final=True)
        if pending == "\r":
            parsed = parse(fields)
            if parsed:
                yield parsed
            pending, fields = "", []
        require(not pending.strip() and not fields, "truncated_sse", 502)
    except UnicodeError:
        raise GatewayError("invalid_upstream_utf8", 502) from None


def encode_event(event):
    return ("event: " + event["type"] + "\ndata: " + dump(event) + "\n\n").encode()


class StreamTransformer:
    def __init__(self, adapter, max_tool=262_144):
        self.adapter = adapter
        self.max_tool = max_tool
        self.text = {}
        self.raw_text = {}
        self.items = {}
        self.completed_items = {}
        self.tools = {}
        self.blocks = {}
        self.finished = False
        self.started = False
        self.sequence = 0

    def process(self, event, raw):
        if raw == "[DONE]":
            require(self.finished, "premature_stream_end", 502)
            return []
        require(not self.finished, "event_after_terminal", 502)
        value = strict_json(raw)
        require(
            isinstance(value, dict) and isinstance(value.get("type"), str), "invalid_event", 502
        )
        require(not event or event == value["type"], "event_type_mismatch", 502)
        result = (
            self.openai(value)
            if self.adapter.prepared.provider == "openai"
            else self.anthropic(value)
        )
        if self.adapter.prepared.provider == "openai":
            for item in result:
                item["sequence_number"] = self.sequence
                self.sequence += 1
        return result

    def finish(self):
        require(self.finished, "upstream_stream_interrupted", 502)

    def text_delta(self, key, value):
        require(isinstance(value, str), "invalid_delta", 502)
        if key not in self.text:
            self.text[key] = TextRestorer(self.adapter.vault)
            self.raw_text[key] = ""
        self.raw_text[key] += value
        return self.text[key].feed(value)

    def openai(self, value):
        kind = value["type"]
        out = copy.deepcopy(value)
        if kind in {"response.created", "response.in_progress"}:
            if kind == "response.created":
                require(not self.started, "duplicate_stream_start", 502)
                self.started = True
            require(not value.get("response", {}).get("output"), "nonempty_stream_start", 502)
            return [out]
        require(self.started, "missing_stream_start", 502)
        if kind == "response.output_item.added":
            item = value["item"]
            require(item["id"] not in self.items, "duplicate_output_item", 502)
            require(
                item.get("type")
                in {
                    "message",
                    "function_call",
                    "custom_tool_call",
                    "reasoning",
                    "tool_search_call",
                },
                "unsupported_response_item",
                502,
            )
            self.items[item["id"]] = item
            if item["type"] in {"function_call", "custom_tool_call"}:
                name = self.adapter.openai_tool(item)
                require(
                    not item.get("arguments", item.get("input", "")), "nonempty_tool_start", 502
                )
                self.tools[item["id"]] = {"raw": "", "complete": False, "name": name}
            elif item["type"] == "tool_search_call":
                require(
                    SEARCH_TOOL in self.adapter.prepared.tools
                    and item.get("execution", "client") == "client",
                    "unknown_response_tool",
                    502,
                )
                require(not item.get("arguments"), "nonempty_tool_start", 502)
            elif item["type"] == "message":
                require(not item.get("content"), "nonempty_content_start", 502)
            return [out]
        if kind in {"response.output_text.delta", "response.refusal.delta"}:
            require(value["item_id"] in self.items, "unknown_output_item", 502)
            key = (value["item_id"], value["content_index"], kind)
            out["delta"] = self.text_delta(key, value["delta"])
            return [out] if out["delta"] else []
        if kind in {"response.output_text.done", "response.refusal.done"}:
            delta_kind = kind.removesuffix("done") + "delta"
            key = (value["item_id"], value["content_index"], delta_kind)
            field = "text" if "output_text" in kind else "refusal"
            require(value[field] == self.raw_text.get(key, ""), "stream_text_mismatch", 502)
            result = []
            if key in self.text:
                tail = self.text.pop(key).feed("", final=True)
                if tail:
                    delta = {k: v for k, v in out.items() if k not in {field, "type"}}
                    delta.update(type=delta_kind, delta=tail)
                    result.append(delta)
            out[field] = self.adapter.vault.restore(value[field])
            return result + [out]
        if kind in {
            "response.function_call_arguments.delta",
            "response.custom_tool_call_input.delta",
        }:
            state = self.tools.get(value["item_id"])
            require(state is not None and not state["complete"], "unexpected_tool_delta", 502)
            require(
                kind.startswith("response." + self.items[value["item_id"]]["type"]),
                "tool_stream_mismatch",
                502,
            )
            state["raw"] += value["delta"]
            require(len(state["raw"].encode()) <= self.max_tool, "tool_buffer_limit", 502)
            return []
        if kind in {
            "response.function_call_arguments.done",
            "response.custom_tool_call_input.done",
        }:
            state = self.tools.get(value["item_id"])
            require(state is not None and not state["complete"], "unexpected_tool_done", 502)
            require(
                kind.startswith("response." + self.items[value["item_id"]]["type"]),
                "tool_stream_mismatch",
                502,
            )
            field = "arguments" if "function_call" in kind else "input"
            require(value[field] == state["raw"], "tool_stream_mismatch", 502)
            if field == "arguments":
                rendered = dump(self.adapter.tool_input(state["name"], strict_json(state["raw"])))
            else:
                rendered = state["raw"]
            state.update(complete=True, rendered=rendered)
            out[field] = rendered
            delta = {k: v for k, v in out.items() if k not in {field, "type"}}
            delta.update(type=kind.removesuffix("done") + "delta", delta=rendered)
            return [delta, out]
        if kind == "response.output_item.done":
            item = value["item"]
            require(item["id"] in self.items, "unknown_output_item", 502)
            require(item["id"] not in self.completed_items, "duplicate_item_done", 502)
            started = self.items[item["id"]]
            require(
                item["type"] == started["type"]
                and all(
                    item.get(k) == started.get(k)
                    for k in ("name", "namespace", "call_id")
                    if started.get(k) is not None
                ),
                "stream_item_mismatch",
                502,
            )
            if item["type"] == "message":
                for index, part in enumerate(item.get("content", [])):
                    field = "text" if part["type"] == "output_text" else "refusal"
                    delta_kind = (
                        "response.output_text.delta"
                        if field == "text"
                        else "response.refusal.delta"
                    )
                    key = (item["id"], index, delta_kind)
                    require(
                        key not in self.text and part[field] == self.raw_text.get(key, ""),
                        "final_text_mismatch",
                        502,
                    )
            if item["id"] in self.tools:
                state = self.tools[item["id"]]
                field = "arguments" if item["type"] == "function_call" else "input"
                require(
                    state["complete"] and item[field] == state["raw"], "tool_stream_mismatch", 502
                )
            out["item"] = self.adapter.oai_item(item)
            self.completed_items[item["id"]] = item
            return [out]
        if kind in {"response.content_part.added", "response.content_part.done"}:
            part = out["part"]
            require(
                part.get("type") in {"output_text", "refusal"}, "unsupported_response_content", 502
            )
            field = "text" if part["type"] == "output_text" else "refusal"
            if kind.endswith("added"):
                require(not part.get(field), "nonempty_content_start", 502)
            else:
                part[field] = self.adapter.vault.restore(part.get(field, ""))
            return [out]
        if kind in {
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_part.done",
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_text.done",
        }:
            return [out]
        if kind in {"response.completed", "response.incomplete"}:
            require(
                not self.text and all(x["complete"] for x in self.tools.values()),
                "unfinished_content",
                502,
            )
            final_items = {item["id"]: item for item in value["response"].get("output", [])}
            require(
                final_items == self.completed_items and set(self.items) == set(final_items),
                "final_response_mismatch",
                502,
            )
            out["response"] = self.adapter.full(value["response"])
            self.finished = True
            return [out]
        if kind in {"response.failed", "error"}:
            raise GatewayError("upstream_generation_failed", 502)
        raise GatewayError("unsupported_stream_event", 502)

    def anthropic(self, value):
        kind = value["type"]
        out = copy.deepcopy(value)
        if kind == "ping":
            return [out]
        if kind == "message_start":
            require(
                not self.started and not value["message"].get("content"),
                "invalid_stream_start",
                502,
            )
            self.started = True
            return [out]
        require(self.started, "missing_stream_start", 502)
        if kind == "content_block_start":
            index, block = value["index"], value["content_block"]
            require(index not in self.blocks, "duplicate_content_block", 502)
            require(
                block["type"] in {"text", "tool_use", "thinking", "redacted_thinking"},
                "unsupported_response_content",
                502,
            )
            self.blocks[index] = copy.deepcopy(block)
            if block["type"] == "tool_use":
                require(
                    block["name"] in self.adapter.prepared.tools and not block.get("input"),
                    "invalid_tool_start",
                    502,
                )
                self.tools[index] = {"raw": "", "name": block["name"], "complete": False}
            elif block["type"] == "text":
                self.text_delta(index, block.get("text", ""))
                out["content_block"]["text"] = ""
                ready = self.text[index].feed("", False)
                require(not block.get("text"), "nonempty_content_start", 502)
                require(not ready, "invalid_text_state", 502)
            return [out]
        if kind == "content_block_delta":
            index, delta = value["index"], value["delta"]
            require(index in self.blocks, "unknown_content_block", 502)
            block = self.blocks[index]
            if delta["type"] == "text_delta" and block["type"] == "text":
                out["delta"]["text"] = self.text_delta(index, delta["text"])
                return [out] if out["delta"]["text"] else []
            if delta["type"] == "input_json_delta" and block["type"] == "tool_use":
                self.tools[index]["raw"] += delta["partial_json"]
                require(
                    len(self.tools[index]["raw"].encode()) <= self.max_tool,
                    "tool_buffer_limit",
                    502,
                )
                return []
            if block["type"] == "thinking" and delta["type"] in {
                "thinking_delta",
                "signature_delta",
            }:
                field = "thinking" if delta["type"] == "thinking_delta" else "signature"
                block[field] = block.get(field, "") + delta[field]
                return [out]
            raise GatewayError("unsupported_content_delta", 502)
        if kind == "content_block_stop":
            index = value["index"]
            require(index in self.blocks, "unknown_content_block", 502)
            block = self.blocks.pop(index)
            prefix = []
            if block["type"] == "tool_use":
                state = self.tools[index]
                raw = state["raw"] or "{}"
                rendered = dump(self.adapter.tool_input(state["name"], strict_json(raw)))
                state["complete"] = True
                prefix = [
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "input_json_delta", "partial_json": rendered},
                    }
                ]
            elif block["type"] == "text":
                tail = self.text.pop(index).feed("", final=True)
                if tail:
                    prefix = [
                        {
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {"type": "text_delta", "text": tail},
                        }
                    ]
            else:
                remember_opaque(block, self.adapter.session, "anthropic")
            return prefix + [out]
        if kind == "message_delta":
            require(not self.blocks, "unfinished_content", 502)
            return [out]
        if kind == "message_stop":
            require(not self.blocks, "unfinished_content", 502)
            self.finished = True
            return [out]
        if kind == "error":
            raise GatewayError("upstream_generation_failed", 502)
        raise GatewayError("unsupported_stream_event", 502)
