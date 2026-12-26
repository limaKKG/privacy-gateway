import copy
import hashlib
import json
import re
from dataclasses import dataclass, field

from jsonschema import Draft202012Validator

from .address_access import AddressChoice
from .attachments import MAX_PARTS, checked_text, encoded_data
from .errors import GatewayError, require
from .personal import is_credential, normalized_key
from .vault import TOKEN, Vault


def strict_json(value):
    def pairs(items):
        out = {}
        for key, item in items:
            require(key not in out, "duplicate_json_key")
            out[key] = item
        return out

    def constant(_):
        raise GatewayError("invalid_json")

    try:
        return json.loads(value, object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, RecursionError, UnicodeError):
        raise GatewayError("invalid_json") from None


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def shape(obj, allowed, required=()):
    require(isinstance(obj, dict), "expected_object")
    require(not set(obj) - set(allowed), "unsupported_field", 422)
    require(not set(required) - set(obj), "missing_field")


def strings(value, depth=0):
    require(depth <= 32, "structure_too_deep", 413)
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item, depth + 1)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from strings(item, depth + 1)


def numeric_values(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        yield str(value)
    elif isinstance(value, list):
        for item in value:
            yield from numeric_values(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from numeric_values(item)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def identifier(value, masker):
    require(
        isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9_.:/-]{1,160}", value)),
        "invalid_identifier",
    )
    return masker.structural(value)


def opaque(item, session, provider):
    require((provider, fingerprint(item)) in session.opaque, "unknown_opaque_state", 422)
    return copy.deepcopy(item)


def remember_opaque(value, session, provider):
    if isinstance(value, list):
        for item in value:
            remember_opaque(item, session, provider)
    elif isinstance(value, dict):
        if value.get("type") in {"reasoning", "thinking", "redacted_thinking"}:
            session.remember(provider, fingerprint(value))
        else:
            for item in value.values():
                if isinstance(item, (list, dict)):
                    remember_opaque(item, session, provider)


def data_value(value, masker, depth=0, header_list=False):
    require(depth <= 24, "structure_too_deep", 413)
    if isinstance(value, str):
        return masker.text(value)
    if isinstance(value, list):
        if (
            header_list
            and len(value) == 2
            and isinstance(value[0], str)
            and is_credential(value[0])
        ):
            return [masker.structural(value[0]), masker.field(value[1], "SECRET")]
        return [data_value(item, masker, depth + 1, header_list) for item in value]
    if isinstance(value, dict):
        out = {}
        named_secret = any(
            normalized_key(k) in {"name", "key", "header", "headername"}
            and isinstance(v, str)
            and is_credential(v)
            for k, v in value.items()
        )
        for key, item in value.items():
            masker.structural(key)
            field = normalized_key(key)
            secret = (
                is_credential(key) or named_secret and field in {"value", "values", "headervalue"}
            )
            label = "SECRET" if secret else masker.policy.field_label(key)
            if label and item is not None and item != "":
                if isinstance(item, (dict, list)) and label == "ADDRESS":
                    out[key] = address_value(item, masker, depth + 1)
                elif (
                    secret
                    and isinstance(item, list)
                    and all(isinstance(v, str) and v for v in item)
                ):
                    out[key] = [masker.field(v, label) for v in item]
                else:
                    out[key] = masker.field(item, label)
            elif (
                re.search(
                    r"(?i)(phone|passport|ssn|tax.?id|account|card|customer.?id|client.?id|user.?id|employee.?id|снилс|инн|телефон|паспорт)",
                    key,
                )
                and isinstance(item, (float, int))
                and not isinstance(item, bool)
            ):
                raise GatewayError("sensitive_numeric_field", 422)
            else:
                out[key] = data_value(
                    item,
                    masker,
                    depth + 1,
                    field in {"headers", "httpheaders", "requestheaders", "responseheaders"},
                )
        return out
    require(value is None or isinstance(value, (int, float, bool)), "unsupported_value")
    return value


def address_value(value, masker, depth):
    require(depth <= 24, "structure_too_deep", 413)
    if isinstance(value, dict):
        return {masker.structural(k): address_value(v, masker, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [address_value(v, masker, depth + 1) for v in value]
    if value is None or value == "":
        return value
    require(isinstance(value, str), "sensitive_numeric_field", 422)
    return masker.field(value, "ADDRESS")


def tool_key(name, namespace=None):
    return (namespace, name) if namespace else name


SEARCH_TOOL = ("tool_search",)
AGENT_DELIVERY_TOOLS = {
    ("collaboration", "spawn_agent"),
    ("collaboration", "send_message"),
    ("collaboration", "followup_task"),
}

CODEX_EXEC_GRAMMAR = r"""
start: pragma_source | plain_source
pragma_source: PRAGMA_LINE NEWLINE SOURCE
plain_source: SOURCE

PRAGMA_LINE: /[ \t]*\/\/ @exec:[^\r\n]*/
NEWLINE: /\r?\n/
SOURCE: /[\s\S]+/
"""


SCHEMA_FIELDS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "description",
    "title",
    "enum",
    "const",
    "default",
    "examples",
    "anyOf",
    "oneOf",
    "allOf",
    "not",
    "$defs",
    "$schema",
    "format",
    "pattern",
    "propertyNames",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "uniqueItems",
    "encrypted",
}


def tool_schema(schema, masker, depth=0, sensitive=False):
    require(depth <= 16, "schema_too_deep", 413)
    if isinstance(schema, bool):
        return schema
    shape(schema, SCHEMA_FIELDS)
    require(
        not sensitive or not {"default", "const", "enum", "examples"} & schema.keys(),
        "sensitive_schema_literal",
        422,
    )
    out = copy.deepcopy(schema)
    for key, value in schema.items():
        if key == "$schema":
            require(
                value
                in {
                    "http://json-schema.org/draft-07/schema#",
                    "https://json-schema.org/draft/2020-12/schema",
                    "https://json-schema.org/draft/2019-09/schema",
                },
                "unsupported_schema_dialect",
                422,
            )
        elif key == "encrypted":
            require(isinstance(value, bool), "invalid_schema")
        elif key == "pattern":
            require(
                isinstance(value, str)
                and value in {r"^[^\n\r]*$", r"^[\s\S]{0,300}$", r"^wf_[a-z0-9-]{6,}$"},
                "unsupported_schema_pattern",
                422,
            )
        elif key in {"description", "title"}:
            out[key] = masker.text(value, definition=True)
        elif key in {"properties", "$defs"}:
            require(isinstance(value, dict), "invalid_schema")
            out[key] = {
                masker.structural(k): tool_schema(
                    v,
                    masker,
                    depth + 1,
                    sensitive
                    or is_credential(k)
                    or bool(masker.policy.field_label(k))
                    or bool(
                        re.search(
                            r"(?i)(password|secret|api.?key|token|passport|phone|ssn|account|card|client.?id|customer.?id|пароль|паспорт|телефон)",
                            k,
                        )
                    ),
                )
                for k, v in value.items()
            }
        elif key in {"items", "not", "additionalProperties", "propertyNames"} and isinstance(
            value, (dict, bool)
        ):
            out[key] = tool_schema(value, masker, depth + 1, sensitive)
        elif key in {"anyOf", "oneOf", "allOf"}:
            require(isinstance(value, list), "invalid_schema")
            out[key] = [tool_schema(x, masker, depth + 1, sensitive) for x in value]
        else:
            for text in strings(value):
                masker.structural(text)
    try:
        Draft202012Validator.check_schema(out)
    except Exception:
        raise GatewayError("invalid_schema") from None
    return out


@dataclass
class Prepared:
    provider: str
    payload: dict
    tools: dict = field(default_factory=dict)
    location: tuple | None = None


class RequestAdapter:
    def __init__(self, masker, session, resolve_file=None, transport_secrets=()):
        self.masker = masker
        self.session = session
        self.tools = {}
        self.resolve_file = resolve_file
        self.transport_secrets = transport_secrets
        self.attachments = {}

    def prepare(self, provider, body, count_tokens=False):
        require(provider in {"openai", "anthropic"}, "invalid_provider")
        for attempt in range(2):
            payload = (
                self.responses(body) if provider == "openai" else self.messages(body, count_tokens)
            )
            bindings = [b for b in self.session.vault.bindings.values() if not b.contextual_number]
            hard = [b for b in bindings if b.source != "model"]
            wire = list(strings(payload)) + list(numeric_values(payload))
            leaked = self.has_visible(wire, hard) or self.has_visible(
                self.masker.cache.values(), bindings
            )
            if not leaked:
                location = self.add_search_area(provider, body, payload)
                return Prepared(provider, payload, self.tools, location)
            require(not attempt, "egress_verification_failed", 422)
            self.masker.cache.clear()
            self.masker.count = self.masker.total_chars = 0
            self.tools.clear()

    @staticmethod
    def has_visible(values, bindings):
        patterns = [b.pattern() for b in bindings]
        return any(
            any(p.search(text) for p in patterns) for text in (TOKEN.sub("", v) for v in values)
        )

    def add_search_area(self, provider, body, payload):
        key = "input" if provider == "openai" else "messages"
        source, target = body, payload
        if isinstance(body[key], list):
            if not body[key]:
                return
            source, target = body[key][-1], payload[key][-1]
            if source.get("role") != "user" or source.get("type", "message") != "message":
                return
            key = "content"
            if isinstance(source[key], list):
                parts = source[key]
                if not parts or not all(
                    isinstance(p, dict) and p.get("type") in {"text", "input_text"} for p in parts
                ):
                    return
                if not all(
                    p["text"].lstrip().startswith(("<system-reminder>", "<environment_context>"))
                    for p in parts[:-1]
                ):
                    return
                source, target, key = parts[-1], target[key][-1], "text"
        masked = target[key]
        target[key] = self.masker.nearby(source[key], masked)
        choice = AddressChoice.from_message(self.masker, source[key], masked, target[key])
        if choice:
            return target, key, choice

    def tools_in(self, tools, provider, namespace=None):
        require(isinstance(tools, list) and len(tools) <= 128, "invalid_tools")
        out = []
        listed = set()
        for tool in tools:
            require(isinstance(tool, dict), "invalid_tools")
            if provider == "openai" and tool.get("type") == "namespace":
                shape(tool, {"type", "name", "description", "tools"}, {"type", "name", "tools"})
                require(namespace is None, "invalid_tool_namespace", 422)
                name = identifier(tool["name"], self.masker)
                require(name not in listed, "duplicate_tool")
                listed.add(name)
                item = {**tool, "tools": self.tools_in(tool["tools"], provider, name)}
                if "description" in tool:
                    item["description"] = self.masker.text(tool["description"], definition=True)
                out.append(item)
                continue
            if provider == "openai" and tool.get("type") == "tool_search":
                shape(
                    tool,
                    {"type", "execution", "description", "parameters"},
                    {"type", "execution", "parameters"},
                )
                require(
                    namespace is None and tool["execution"] == "client",
                    "hosted_tool_execution_unsupported",
                    422,
                )
                require(SEARCH_TOOL not in listed, "duplicate_tool")
                listed.add(SEARCH_TOOL)
                item = {**tool, "parameters": tool_schema(tool["parameters"], self.masker)}
                if "description" in tool:
                    item["description"] = self.masker.text(tool["description"], definition=True)
                self.tools[SEARCH_TOOL] = item
                out.append(item)
                continue
            if provider == "openai":
                shape(
                    tool,
                    {
                        "type",
                        "name",
                        "description",
                        "parameters",
                        "strict",
                        "format",
                        "defer_loading",
                    },
                    {"type", "name"},
                )
                require(tool["type"] in {"function", "custom"}, "unsupported_tool", 422)
            else:
                shape(
                    tool,
                    {
                        "name",
                        "description",
                        "input_schema",
                        "cache_control",
                        "type",
                        "eager_input_streaming",
                        "strict",
                        "defer_loading",
                        "allowed_callers",
                        "input_examples",
                    },
                    {"name", "input_schema"},
                )
                require(tool.get("type", "custom") in {"custom", None}, "unsupported_tool", 422)
                require(tool.get("defer_loading", False) is False, "tool_search_unsupported", 422)
                require(
                    tool.get("allowed_callers", ["direct"]) == ["direct"],
                    "hosted_tool_execution_unsupported",
                    422,
                )
            name = identifier(tool["name"], self.masker)
            key_name = tool_key(name, namespace)
            require(name not in listed, "duplicate_tool")
            listed.add(name)
            item = copy.deepcopy(tool)
            for option in {"strict", "eager_input_streaming", "defer_loading"} & tool.keys():
                require(isinstance(tool[option], bool), "invalid_tool_option")
            if "description" in tool:
                item["description"] = self.masker.text(tool["description"], definition=True)
            if "input_examples" in tool:
                require(
                    isinstance(tool["input_examples"], list) and len(tool["input_examples"]) <= 16,
                    "invalid_tool_examples",
                )
                item["input_examples"] = data_value(tool["input_examples"], self.masker)
            if "cache_control" in tool:
                item["cache_control"] = self.cache(tool["cache_control"])
            key = "parameters" if provider == "openai" else "input_schema"
            if key in tool:
                item[key] = tool_schema(tool[key], self.masker)
            if "format" in tool:
                fmt = tool["format"]
                shape(fmt, {"type", "syntax", "definition"}, {"type"})
                literal = None
                if name == "exec" and fmt.get("type") == "grammar" and fmt.get("syntax") == "lark":
                    literal = CODEX_EXEC_GRAMMAR
                for text in strings(fmt):
                    self.masker.structural(text, protocol_literal=literal)
            require(
                key_name not in self.tools or self.tools[key_name] == item,
                "conflicting_tool_definition",
                422,
            )
            require(len(self.tools) < 512 or key_name in self.tools, "invalid_tools", 413)
            self.tools[key_name] = item
            out.append(item)
        return out

    def cache(self, value):
        shape(value, {"type", "ttl"}, {"type"})
        require(
            value["type"] == "ephemeral" and value.get("ttl", "5m") in {"5m", "1h"},
            "unsupported_cache_control",
        )
        return copy.deepcopy(value)

    def result_text(self, value):
        require(isinstance(value, str), "expected_text")
        if value.lstrip().startswith(("{", "[")):
            try:
                parsed = strict_json(value)
            except GatewayError as error:
                if error.code != "invalid_json":
                    raise
            else:
                clean = data_value(parsed, self.masker)
                return dump(clean) if clean != parsed else value
        return self.masker.text(value)

    def file_text(self, identity, image):
        require(self.resolve_file is not None, "local_file_not_found", 404)
        item = self.resolve_file(identity)
        require(not image or item.kind in {"jpeg", "png"}, "attachment_type_mismatch", 422)
        return item.text

    def attachment(self, part):
        key = id(part)
        if key not in self.attachments:
            require(len(self.attachments) < MAX_PARTS, "too_many_attachments", 413)
            value = self.read_attachment(part)
            require(
                not any(s in value for s in self.transport_secrets),
                "transport_credential_in_payload",
                422,
            )
            self.attachments[key] = value
        text = self.result_text(self.attachments[key])
        context = part.get("context")
        if context is not None:
            require(isinstance(context, str), "invalid_attachment", 422)
            if context:
                text = self.masker.text(checked_text(context)) + "\n" + text
        return "[Attachment text extracted locally]\n" + text

    def read_attachment(self, part):
        kind = part["type"]
        if kind == "input_file":
            shape(part, {"type", "filename", "file_data", "file_id"})
            require(("file_id" in part) != ("file_data" in part), "invalid_attachment", 422)
            if "file_id" in part:
                return self.file_text(part["file_id"], False)
            return encoded_data(part["file_data"], filename=part.get("filename", ""))
        if kind == "input_image":
            shape(part, {"type", "detail", "image_url", "file_id"})
            require(
                part.get("detail", "auto") in {"low", "auto", "high", "original"},
                "invalid_attachment",
                422,
            )
            require(("file_id" in part) != ("image_url" in part), "invalid_attachment", 422)
            if "file_id" in part:
                return self.file_text(part["file_id"], True)
            url = part["image_url"]
            require(isinstance(url, str) and url.startswith("data:"), "remote_attachment", 422)
            return encoded_data(url, image=True)
        image = kind == "image"
        allowed = {"type", "source", "cache_control"}
        shape(part, allowed if image else allowed | {"title", "context", "citations"}, {"source"})
        require(isinstance(part.get("title", ""), str), "invalid_attachment", 422)
        if "citations" in part:
            shape(part["citations"], {"enabled"})
            require(
                part["citations"].get("enabled", False) is False,
                "attachment_citations_unsupported",
                422,
            )
        source = part["source"]
        require(isinstance(source, dict), "invalid_attachment", 422)
        if source.get("type") == "file":
            shape(source, {"type", "file_id"}, {"file_id"})
            value = self.file_text(source["file_id"], image)
        elif source.get("type") == "base64":
            shape(source, {"type", "data", "media_type"}, {"data", "media_type"})
            value = encoded_data(source["data"], source["media_type"], image=image)
        elif source.get("type") == "text" and not image:
            shape(source, {"type", "data", "media_type"}, {"data", "media_type"})
            require(source["media_type"] == "text/plain", "attachment_type_unsupported", 422)
            value = checked_text(source["data"])
        else:
            raise GatewayError("unsupported_attachment_source", 422)
        return value

    def oai_content(self, content, result=False, attachments=False):
        clean_text = self.result_text if result else self.masker.text
        if isinstance(content, str):
            return clean_text(content)
        require(isinstance(content, list), "invalid_content")
        out = []
        for part in content:
            if (
                (attachments or result)
                and isinstance(part, dict)
                and part.get("type") in {"input_file", "input_image"}
            ):
                out.append({"type": "input_text", "text": self.attachment(part)})
                continue
            require(
                isinstance(part, dict)
                and part.get("type") in {"input_text", "output_text", "refusal"},
                "unsupported_content",
                422,
            )
            field = "refusal" if part["type"] == "refusal" else "text"
            allowed = {"type", field} | (
                {"annotations", "logprobs"} if part["type"] == "output_text" else set()
            )
            shape(part, allowed, {"type", field})
            for key in ("annotations", "logprobs"):
                require(not part.get(key), "unsupported_content", 422)
            item = copy.deepcopy(part)
            key = "refusal" if part["type"] == "refusal" else "text"
            require(key in part, "missing_text")
            item[key] = clean_text(part[key])
            out.append(item)
        return out

    def oai_item(self, item):
        require(isinstance(item, dict), "invalid_input_item")
        kind = item.get("type", "message")
        if kind == "reasoning":
            return opaque(item, self.session, "openai")
        if kind == "agent_message":
            shape(item, {"type", "id", "author", "recipient", "content"}, {"type", "author", "recipient", "content"})
            out = dict(item)
            for field in ("author", "recipient"):
                out[field] = identifier(item[field], self.masker)
            require(isinstance(item["content"], list) and item["content"], "invalid_agent_content", 422)
            out["content"] = []
            for part in item["content"]:
                if isinstance(part, dict) and part.get("type") == "encrypted_content":
                    shape(part, {"type", "encrypted_content"}, {"type", "encrypted_content"})
                    value = part["encrypted_content"]
                    require(
                        isinstance(value, str)
                        and ("codex-delivery", fingerprint(value)) in self.session.opaque,
                        "unknown_agent_delivery",
                        422,
                    )
                    out["content"].append(dict(part))
                else:
                    out["content"].extend(self.oai_content([part], attachments=True))
        elif kind == "additional_tools":
            shape(item, {"type", "id", "role", "tools"}, {"type", "role", "tools"})
            require(item["role"] == "developer", "invalid_role")
            out = {**item, "tools": self.tools_in(item["tools"], "openai")}
        elif kind == "message":
            shape(item, {"type", "id", "role", "content", "status", "phase"}, {"role", "content"})
            require(item["role"] in {"user", "assistant", "system", "developer"}, "invalid_role")
            out = copy.deepcopy(item)
            out["content"] = self.oai_content(item["content"], attachments=item["role"] == "user")
        elif kind in {"function_call", "custom_tool_call"}:
            key = "arguments" if kind == "function_call" else "input"
            shape(
                item,
                {"type", "id", "call_id", "name", "namespace", key, "status"},
                {"type", "call_id", "name", key},
            )
            out = copy.deepcopy(item)
            out["name"] = identifier(item["name"], self.masker)
            out[key] = (
                dump(data_value(strict_json(item[key]), self.masker))
                if key == "arguments"
                else self.masker.text(item[key])
            )
        elif kind in {"function_call_output", "custom_tool_call_output"}:
            shape(
                item, {"type", "id", "call_id", "output", "status"}, {"type", "call_id", "output"}
            )
            out = copy.deepcopy(item)
            out["output"] = self.oai_content(item["output"], result=True)
        elif kind in {"tool_search_call", "tool_search_output"}:
            field = "arguments" if kind == "tool_search_call" else "tools"
            shape(
                item,
                {"type", "id", "call_id", "execution", "status", field},
                {"type", "call_id", field},
            )
            require(
                item.get("execution", "client") == "client",
                "hosted_tool_execution_unsupported",
                422,
            )
            out = dict(item)
            out[field] = (
                data_value(item[field], self.masker)
                if field == "arguments"
                else self.tools_in(item[field], "openai")
            )
        else:
            raise GatewayError("unsupported_input_item", 422)
        for key in {"id", "call_id", "status", "phase", "namespace"} & item.keys():
            out[key] = identifier(item[key], self.masker)
        return out

    def responses(self, body):
        shape(
            body,
            {
                "model",
                "input",
                "instructions",
                "stream",
                "store",
                "tools",
                "tool_choice",
                "parallel_tool_calls",
                "max_output_tokens",
                "temperature",
                "top_p",
                "reasoning",
                "text",
                "include",
                "service_tier",
                "truncation",
                "metadata",
                "client_metadata",
                "prompt_cache_key",
                "safety_identifier",
                "previous_response_id",
                "background",
            },
            {"model", "input"},
        )
        require(body.get("previous_response_id") is None, "server_history_unsupported", 422)
        require(body.get("background", False) is False, "background_unsupported", 422)
        out = copy.deepcopy(body)
        out.pop("previous_response_id", None)
        if "client_metadata" in out:
            require(isinstance(out["client_metadata"], dict), "invalid_client_metadata")
            out.pop("client_metadata")
        out["model"] = identifier(body["model"], self.masker)
        out["store"] = False
        out["input"] = (
            self.masker.text(body["input"])
            if isinstance(body["input"], str)
            else [self.oai_item(item) for item in body["input"]]
            if isinstance(body["input"], list)
            else None
        )
        require(out["input"] is not None, "invalid_input")
        if "instructions" in body:
            out["instructions"] = self.masker.text(body["instructions"])
        if "tools" in body:
            out["tools"] = self.tools_in(body["tools"], "openai")
        if "tool_choice" in body:
            out["tool_choice"] = self.tool_choice(body["tool_choice"], "openai")
        if "reasoning" in body:
            shape(body["reasoning"], {"effort", "summary", "context"})
            require(
                body["reasoning"].get("context", "all_turns") == "all_turns",
                "unsupported_reasoning_context",
                422,
            )
            for text in strings(body["reasoning"]):
                self.masker.structural(text)
        if "text" in body:
            shape(body["text"], {"format", "verbosity"})
            fmt = body["text"].get("format", {"type": "text"})
            shape(fmt, {"type"}, {"type"})
            require(fmt["type"] == "text", "structured_output_unsupported", 422)
            for text in strings(body["text"]):
                self.masker.structural(text)
        require(
            isinstance(body.get("include", []), list)
            and all(x == "reasoning.encrypted_content" for x in body.get("include", [])),
            "unsupported_include",
            422,
        )
        for key in {"prompt_cache_key", "safety_identifier"} & body.keys():
            out[key] = self.masker.text(body[key])
        if "metadata" in body:
            out["metadata"] = data_value(body["metadata"], self.masker)
        self.options(body)
        return out

    def options(self, body):
        for key in {"stream", "parallel_tool_calls", "store", "background"} & body.keys():
            require(isinstance(body[key], bool), "invalid_option")
        for key in {
            "max_output_tokens",
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
        } & body.keys():
            require(
                isinstance(body[key], (int, float)) and not isinstance(body[key], bool),
                "invalid_option",
            )
        for key in {"service_tier", "truncation"} & body.keys():
            identifier(body[key], self.masker)

    def tool_choice(self, value, provider):
        if isinstance(value, str):
            require(value in {"auto", "none", "required"}, "invalid_tool_choice")
            return value
        shape(value, {"type", "name", "disable_parallel_tool_use"}, {"type"})
        require(
            "disable_parallel_tool_use" not in value
            or isinstance(value["disable_parallel_tool_use"], bool),
            "invalid_tool_choice",
        )
        choices = (
            {"function", "custom"} if provider == "openai" else {"auto", "any", "tool", "none"}
        )
        require(value["type"] in choices, "unsupported_tool_choice")
        if "name" in value:
            identifier(value["name"], self.masker)
            require(value["name"] in self.tools, "unknown_tool")
        return copy.deepcopy(value)

    def ant_content(self, content, result=False, attachments=False):
        clean_text = self.result_text if result else self.masker.text
        if isinstance(content, str):
            return clean_text(content)
        require(isinstance(content, list), "invalid_content")
        out = []
        for part in content:
            require(isinstance(part, dict), "invalid_content")
            kind = part.get("type")
            if kind in {"thinking", "redacted_thinking"}:
                out.append(opaque(part, self.session, "anthropic"))
                continue
            if kind == "text":
                shape(part, {"type", "text", "cache_control"}, {"type", "text"})
                item = {"type": "text", "text": clean_text(part["text"])}
            elif kind in {"document", "image"} and (attachments or result):
                item = {"type": "text", "text": self.attachment(part)}
            elif kind == "tool_use":
                shape(
                    part,
                    {"type", "id", "name", "input", "cache_control"},
                    {"type", "id", "name", "input"},
                )
                item = {
                    "type": kind,
                    "id": identifier(part["id"], self.masker),
                    "name": identifier(part["name"], self.masker),
                    "input": data_value(part["input"], self.masker),
                }
            elif kind == "tool_result":
                shape(
                    part,
                    {"type", "tool_use_id", "content", "is_error", "cache_control"},
                    {"type", "tool_use_id", "content"},
                )
                value = part["content"]
                if isinstance(value, list):
                    require(
                        all(
                            isinstance(x, dict) and x.get("type") in {"text", "image", "document"}
                            for x in value
                        ),
                        "unsupported_tool_result",
                        422,
                    )
                item = {
                    "type": kind,
                    "tool_use_id": identifier(part["tool_use_id"], self.masker),
                    "content": self.ant_content(value, result=True),
                }
                if "is_error" in part:
                    require(isinstance(part["is_error"], bool), "invalid_option")
                    item["is_error"] = part["is_error"]
            else:
                raise GatewayError("unsupported_content", 422)
            if "cache_control" in part:
                item["cache_control"] = self.cache(part["cache_control"])
            out.append(item)
        return out

    def messages(self, body, count_tokens=False):
        shape(
            body,
            {
                "model",
                "messages",
                "system",
                "stream",
                "max_tokens",
                "temperature",
                "top_p",
                "top_k",
                "stop_sequences",
                "tools",
                "tool_choice",
                "thinking",
                "metadata",
                "service_tier",
                "output_config",
                "cache_control",
            },
            {"model", "messages"} if count_tokens else {"model", "messages", "max_tokens"},
        )
        out = copy.deepcopy(body)
        out["model"] = identifier(body["model"], self.masker)
        if "cache_control" in body:
            out["cache_control"] = self.cache(body["cache_control"])
        require(isinstance(body["messages"], list), "invalid_messages")
        out["messages"] = []
        for message in body["messages"]:
            shape(message, {"role", "content"}, {"role", "content"})
            require(message["role"] in {"user", "assistant"}, "invalid_role")
            out["messages"].append(
                {
                    "role": message["role"],
                    "content": self.ant_content(
                        message["content"], attachments=message["role"] == "user"
                    ),
                }
            )
        if "system" in body:
            if isinstance(body["system"], list):
                require(
                    all(isinstance(x, dict) and x.get("type") == "text" for x in body["system"]),
                    "invalid_system",
                )
            out["system"] = self.ant_content(body["system"])
        if "tools" in body:
            out["tools"] = self.tools_in(body["tools"], "anthropic")
        if "tool_choice" in body:
            out["tool_choice"] = self.tool_choice(body["tool_choice"], "anthropic")
        if "thinking" in body:
            shape(body["thinking"], {"type", "budget_tokens"}, {"type"})
            require(
                body["thinking"]["type"] in {"enabled", "disabled", "adaptive"}, "invalid_thinking"
            )
            require(
                "budget_tokens" not in body["thinking"]
                or isinstance(body["thinking"]["budget_tokens"], int),
                "invalid_thinking",
            )
        if "output_config" in body:
            shape(body["output_config"], {"effort", "format"})
            require(
                body["output_config"].get("format") is None, "structured_output_unsupported", 422
            )
            require(
                body["output_config"].get("effort")
                in {None, "low", "medium", "high", "xhigh", "max"},
                "invalid_effort",
            )
        if "metadata" in body:
            shape(body["metadata"], {"user_id"})
            out["metadata"] = data_value(body["metadata"], self.masker)
        if "stop_sequences" in body:
            require(isinstance(body["stop_sequences"], list), "invalid_stop_sequences")
            out["stop_sequences"] = [self.masker.structural(x) for x in body["stop_sequences"]]
        self.options(body)
        return out


class ResponseAdapter:
    def __init__(self, prepared, session, restoration):
        self.prepared = prepared
        self.session = session
        self.restoration = restoration
        visible = set(TOKEN.findall(dump(prepared.payload)))
        self.vault = Vault()
        self.vault.bindings = {k: v for k, v in session.vault.bindings.items() if k in visible}

    def openai_tool(self, item):
        name = tool_key(item["name"], item.get("namespace"))
        tool = self.prepared.tools.get(name)
        expected = "function" if item["type"] == "function_call" else "custom"
        require(
            tool is not None
            and tool.get("type", "function" if "parameters" in tool else None) == expected,
            "unknown_response_tool",
            502,
        )
        return name

    def tool_input(self, name, value):
        require(name in self.prepared.tools, "unknown_response_tool", 502)
        tool = self.prepared.tools[name]
        schema = tool.get("parameters", tool.get("input_schema"))
        if schema is not None:
            require(
                Draft202012Validator(schema).is_valid(value),
                "invalid_tool_arguments",
                502,
            )
        allowed = self.restoration.get(name, [])

        def walk(item, path=""):
            if isinstance(item, str):
                return self.vault.restore(item, path in allowed)
            if isinstance(item, list):
                return [walk(x, f"{path}/{i}") for i, x in enumerate(item)]
            if isinstance(item, dict):
                return {
                    k: walk(v, path + "/" + k.replace("~", "~0").replace("/", "~1"))
                    for k, v in item.items()
                }
            return item

        out = walk(value)
        if schema is not None:
            require(
                Draft202012Validator(schema).is_valid(out),
                "restoration_schema_mismatch",
                502,
            )
        if name in AGENT_DELIVERY_TOOLS and isinstance(value, dict):
            message = value.get("message")
            if isinstance(message, str) and schema and schema.get("properties", {}).get("message", {}).get("encrypted") is True:
                self.session.remember("codex-delivery", fingerprint(message))
                out["message"] = message
        return out

    def oai_item(self, item):
        out = copy.deepcopy(item)
        kind = item.get("type")
        if kind == "message":
            for part in out.get("content", []):
                if part.get("type") in {"output_text", "refusal"}:
                    key = "text" if part["type"] == "output_text" else "refusal"
                    part[key] = self.vault.restore(part[key])
                else:
                    raise GatewayError("unsupported_response_content", 502)
        elif kind == "function_call":
            out["arguments"] = dump(
                self.tool_input(self.openai_tool(item), strict_json(item["arguments"]))
            )
        elif kind == "custom_tool_call":
            self.openai_tool(item)
        elif kind == "tool_search_call":
            require(
                item.get("execution", "client") == "client",
                "hosted_tool_execution_unsupported",
                502,
            )
            out["arguments"] = self.tool_input(SEARCH_TOOL, item["arguments"])
        elif kind == "reasoning":
            remember_opaque(item, self.session, "openai")
        else:
            raise GatewayError("unsupported_response_item", 502)
        return out

    def full(self, value):
        require(isinstance(value, dict), "invalid_upstream_response", 502)
        out = copy.deepcopy(value)
        if self.prepared.provider == "openai":
            require(isinstance(value.get("output"), list), "invalid_upstream_response", 502)
            out["output"] = [self.oai_item(x) for x in value["output"]]
        else:
            require(isinstance(value.get("content"), list), "invalid_upstream_response", 502)
            for part in out["content"]:
                if part.get("type") == "text":
                    part["text"] = self.vault.restore(part["text"])
                elif part.get("type") == "tool_use":
                    part["input"] = self.tool_input(part["name"], part["input"])
                elif part.get("type") in {"thinking", "redacted_thinking"}:
                    remember_opaque(part, self.session, "anthropic")
                else:
                    raise GatewayError("unsupported_response_content", 502)
        return out
