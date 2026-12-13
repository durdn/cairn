"""The text and function-call subset of Responses used by the private DSH runner."""

import json

from .chat import text_content
from .ledger import Conflict


def decode_request(body):
    allowed = {
        "model",
        "input",
        "instructions",
        "tools",
        "previous_response_id",
        "reasoning",
        "max_output_tokens",
        "temperature",
        "top_p",
        "stream",
        "store",
    }
    if (
        set(body) - allowed
        or body.get("stream", False)
        or body.get("store", True) is not True
    ):
        raise Conflict(
            "this local Responses endpoint supports stored, non-streaming text and function calls"
        )
    previous = body.get("previous_response_id")
    if previous is not None and (
        not isinstance(previous, str) or not previous.startswith("resp_")
    ):
        raise Conflict("invalid previous_response_id")
    messages = []
    instructions = body.get("instructions")
    if instructions is not None:
        if previous is not None or not isinstance(instructions, str):
            raise Conflict("supply the session instructions on the first response")
        messages.append({"role": "system", "content": instructions})
    items = body["input"]
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    if not isinstance(items, list) or not items:
        raise Conflict("response input must contain a new message or tool result")
    for item in items:
        if item.get("type") == "function_call_output":
            if not isinstance(item.get("call_id"), str):
                raise Conflict("a function result needs its call_id")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item["call_id"],
                    "content": text_content(item["output"]),
                }
            )
        elif item.get("type", "message") == "message" and item.get("role") in (
            "system",
            "developer",
            "user",
        ):
            messages.append(
                {"role": item["role"], "content": text_content(item["content"])}
            )
        else:
            raise Conflict("unsupported response input item")
    tools = None
    if "tools" in body:
        tools = []
        for entry in body["tools"]:
            if entry.get("type") != "function" or not isinstance(
                entry.get("name"), str
            ):
                raise Conflict("expected a function tool declaration")
            tools.append(
                {
                    "type": "function",
                    "function": {k: v for k, v in entry.items() if k != "type"},
                }
            )
    request = {"model": body["model"], "messages": messages}
    for src, dst in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("max_output_tokens", "max_tokens"),
    ):
        if src in body:
            request[dst] = body[src]
    if "reasoning" in body:
        request["reasoning_effort"] = body["reasoning"]["effort"]
    if tools is not None:
        request["tools"] = tools
    return request, previous


def encode_response(receipt, model):
    message, finish, usage = receipt["result"]
    rid = receipt["id"]
    output = []
    if message.get("reasoning_content"):
        output.append(
            {
                "type": "reasoning",
                "id": "rs_" + rid[5:],
                "summary": [
                    {"type": "summary_text", "text": message["reasoning_content"]}
                ],
            }
        )
    if message.get("content"):
        output.append(
            {
                "type": "message",
                "id": "msg_" + rid[5:],
                "role": "assistant",
                "status": "incomplete" if finish == "length" else "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": message["content"],
                        "annotations": [],
                    }
                ],
            }
        )
    for call in message.get("tool_calls", []):
        f = call["function"]
        output.append(
            {
                "type": "function_call",
                "id": "fc_" + call["id"],
                "call_id": call["id"],
                "name": f["name"],
                "arguments": f["arguments"]
                if isinstance(f["arguments"], str)
                else json.dumps(f["arguments"]),
                "status": "completed",
            }
        )
    return {
        "object": "response",
        "id": rid,
        "model": model,
        "created_at": receipt["created"],
        "previous_response_id": receipt.get("parent"),
        "status": "incomplete" if finish == "length" else "completed",
        "incomplete_details": {"reason": "max_output_tokens"}
        if finish == "length"
        else None,
        "output": output,
        "usage": {
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
        },
    }
