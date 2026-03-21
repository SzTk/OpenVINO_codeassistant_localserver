import openvino_genai as ov_genai
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Any, Dict, List, Optional, Union
from jinja2 import Template
import json, uvicorn, time, uuid, re, threading

MODEL_PATH = r"C:\Users\takay\MyWork\qwen35_VSCode\openvino\qwen25-coder-7b-ov"
MODEL_ID = "qwen2.5-coder-7b-instruct-ov"

# ---------------------------------------------------------------------------
# GPU stability config (Arc iGPU)
# Tweak if you experience black screens / driver resets (TDR).
#
# PERFORMANCE_HINT:
#   "LATENCY"     — single stream, lowest memory usage (recommended for stability)
#   "THROUGHPUT"  — multiple streams, higher memory, faster for batched workloads
# ---------------------------------------------------------------------------
_gpu_config: dict = {
    "PERFORMANCE_HINT": "LATENCY",
}

with open(MODEL_PATH + r"\chat_template.jinja", encoding="utf-8") as f:
    chat_template_str = f.read()

print("Loading model on GPU (Arc)...")
print(f"  GPU config: {_gpu_config}")
pipe = ov_genai.LLMPipeline(MODEL_PATH, device="GPU", **_gpu_config)
print("Model loaded.")

app = FastAPI()

# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class ToolFunction(BaseModel):
    name: str
    arguments: str  # JSON string

class ToolCall(BaseModel):
    id: str
    type: str = "function"
    function: ToolFunction

class Message(BaseModel):
    role: str
    content: Optional[Union[str, List[Any]]] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None

class FunctionDef(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None

class Tool(BaseModel):
    type: str = "function"
    function: FunctionDef

class ChatRequest(BaseModel):
    model: str
    messages: List[Message]
    max_tokens: Optional[int] = 2048
    temperature: Optional[float] = 0.7
    stream: Optional[bool] = False
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[Any] = None

# ---------------------------------------------------------------------------
# Chat template helpers
# ---------------------------------------------------------------------------

def _msg_to_dict(m: Message) -> dict:
    """Convert a Message to a plain dict for the Jinja template."""
    d: dict = {"role": m.role}
    if m.content is not None:
        # content may be a list (e.g. tool-result messages from some clients)
        if isinstance(m.content, list):
            # flatten to text
            parts = []
            for item in m.content:
                if isinstance(item, dict):
                    parts.append(item.get("text", str(item)))
                else:
                    parts.append(str(item))
            d["content"] = "\n".join(parts)
        else:
            d["content"] = m.content
    if m.tool_calls:
        d["tool_calls"] = [tc.model_dump() for tc in m.tool_calls]
    if m.tool_call_id:
        d["tool_call_id"] = m.tool_call_id
    if m.name:
        d["name"] = m.name
    return d

def apply_chat_template(messages: List[Message], tools: Optional[List[Tool]] = None) -> str:
    tools_list = None
    if tools:
        tools_list = []
        for t in tools:
            entry = {"type": t.type, "function": {}}
            entry["function"]["name"] = t.function.name
            if t.function.description:
                entry["function"]["description"] = t.function.description
            if t.function.parameters:
                entry["function"]["parameters"] = t.function.parameters
            tools_list.append(entry)

    try:
        tmpl = Template(chat_template_str)
        msgs = [_msg_to_dict(m) for m in messages]
        return tmpl.render(
            messages=msgs,
            tools=tools_list,
            add_generation_prompt=True,
            bos_token="",
            eos_token="<|im_end|>",
        )
    except Exception:
        # Fallback: plain chatml without tools
        parts = []
        for m in messages:
            d = _msg_to_dict(m)
            content = d.get("content", "")
            parts.append(f"<|im_start|>{m.role}\n{content}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)

# ---------------------------------------------------------------------------
# Tool-call parser
# ---------------------------------------------------------------------------

_TOOL_CALL_XML_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
# Matches ```json ... ``` blocks whose content has "name" + "arguments" keys
_TOOL_CALL_MD_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

def _try_parse_tool_obj(raw: str):
    """Return a tool_call dict if raw JSON looks like a tool call, else None."""
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict) or "name" not in obj:
            return None
        args = obj.get("arguments", {})
        return {
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "type": "function",
            "function": {
                "name": obj["name"],
                "arguments": json.dumps(args, ensure_ascii=False)
                if not isinstance(args, str) else args,
            },
        }
    except json.JSONDecodeError:
        return None

def parse_tool_calls(text: str):
    """
    Return (content_text, tool_calls_list | None).
    Handles two formats Qwen2.5 may emit:
      1. <tool_call>{"name": ..., "arguments": ...}</tool_call>
      2. ```json\\n{"name": ..., "arguments": ...}\\n```
    """
    tool_calls = []
    clean = text

    # Format 1: XML tags
    for raw in _TOOL_CALL_XML_RE.findall(text):
        tc = _try_parse_tool_obj(raw)
        if tc:
            tool_calls.append(tc)
    if tool_calls:
        clean = _TOOL_CALL_XML_RE.sub("", text).strip()
        return clean, tool_calls

    # Format 2: markdown code block
    for raw in _TOOL_CALL_MD_RE.findall(text):
        tc = _try_parse_tool_obj(raw)
        if tc:
            tool_calls.append(tc)
    if tool_calls:
        clean = _TOOL_CALL_MD_RE.sub("", text).strip()
        return clean, tool_calls

    # Format 3: bare JSON object (no wrapper at all)
    stripped = text.strip()
    if stripped.startswith("{"):
        tc = _try_parse_tool_obj(stripped)
        if tc:
            return "", [tc]

    return text, None

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}

@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    prompt = apply_chat_template(req.messages, req.tools)
    config = ov_genai.GenerationConfig()
    config.max_new_tokens = req.max_tokens or 2048
    cid = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    created = int(time.time())

    if req.stream:
        # When tools are present we must buffer the full output first so we can
        # detect <tool_call> blocks and emit them as proper tool_calls chunks.
        # For plain chat (no tools) we stream tokens immediately.
        if req.tools:
            tokens: list = []
            done_event = threading.Event()

            def run_buffered():
                pipe.generate(prompt, config, streamer=lambda t: tokens.append(t) or None)
                done_event.set()

            threading.Thread(target=run_buffered).start()
            done_event.wait()

            full_text = "".join(tokens).strip()
            print(f"\n[DEBUG] raw output:\n{full_text}\n[/DEBUG]\n")
            content, tool_calls = parse_tool_calls(full_text)
            print(f"[DEBUG] tool_calls: {tool_calls}\n")

            def generate_sse_tool():
                if tool_calls:
                    # First chunk: role + empty content
                    yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL_ID, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': None}, 'finish_reason': None}]})}\n\n"
                    # Tool call chunk(s)
                    for i, tc in enumerate(tool_calls):
                        yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL_ID, 'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': i, 'id': tc['id'], 'type': 'function', 'function': {'name': tc['function']['name'], 'arguments': tc['function']['arguments']}}]}, 'finish_reason': None}]})}\n\n"
                    # Done chunk
                    yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL_ID, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]})}\n\n"
                else:
                    yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL_ID, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': content}, 'finish_reason': None}]})}\n\n"
                    yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL_ID, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(generate_sse_tool(), media_type="text/event-stream")

        else:
            collected: list = []
            done_event = threading.Event()

            def token_streamer(token: str):
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": token}, "finish_reason": None}],
                }
                collected.append(json.dumps(chunk, ensure_ascii=False))
                return None

            def run():
                pipe.generate(prompt, config, streamer=token_streamer)
                done_event.set()

            threading.Thread(target=run).start()

            def generate_sse():
                sent = 0
                while not done_event.is_set() or sent < len(collected):
                    while sent < len(collected):
                        yield f"data: {collected[sent]}\n\n"
                        sent += 1
                    time.sleep(0.01)

                done_chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(generate_sse(), media_type="text/event-stream")

    else:
        raw = pipe.generate(prompt, config)
        text = str(raw).strip()
        content, tool_calls = parse_tool_calls(text)

        if tool_calls:
            message = {"role": "assistant", "content": content or None, "tool_calls": tool_calls}
            finish_reason = "tool_calls"
        else:
            message = {"role": "assistant", "content": content}
            finish_reason = "stop"

        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": MODEL_ID,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
