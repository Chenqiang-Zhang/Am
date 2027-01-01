import json
import os
import urllib.request
from collections.abc import Iterator

import numpy as np

LLM_BASE_URL = os.environ["LLM_BASE_URL"]
DEFAULT_LLM_MODEL = os.environ["DEFAULT_LLM_MODEL"]
BUILD_LLM_MODEL = os.environ["BUILD_LLM_MODEL"]
EMBED_BASE_URL = os.environ["EMBED_BASE_URL"]
EMBED_MODEL = os.environ["EMBED_MODEL"]


def _post(url: str, body: dict, timeout: float):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=timeout)


def _chat(
    messages: list[dict],
    model: str,
    timeout: float,
    max_tokens: int | None,
    reasoning_effort: str | None,
    response_format: dict | None = None,
    stream: bool = False,
):
    body = {"model": model, "messages": messages, "temperature": 0, "seed": 0, "stream": stream}
    if response_format is not None:
        body["response_format"] = response_format
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    return _post(LLM_BASE_URL + "/v1/chat/completions", body, timeout)


def _schema_format(schema: dict) -> dict:
    return {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}


def complete_json(
    messages: list[dict],
    schema: dict | None,
    model: str,
    timeout: float = 600,
    max_tokens: int | None = None,
    reasoning_effort: str | None = "none",
) -> dict:
    response_format = {"type": "json_object"}
    if schema is not None:
        response_format = _schema_format(schema)
    with _chat(messages, model, timeout, max_tokens, reasoning_effort, response_format) as response:
        answer = json.loads(response.read())
    try:
        return json.loads(answer["choices"][0]["message"]["content"])
    except json.JSONDecodeError:
        return {}


def stream_json(
    messages: list[dict], schema: dict, model: str, timeout: float = 600, max_tokens: int | None = None
) -> Iterator[str]:
    with _chat(messages, model, timeout, max_tokens, "none", _schema_format(schema), stream=True) as response:
        for line in response:
            data = line.decode().strip().removeprefix("data: ")
            if data == "[DONE]":
                return
            if data:
                for choice in json.loads(data)["choices"]:
                    yield choice["delta"].get("content", "")


def complete_text(
    messages: list[dict],
    model: str,
    timeout: float = 600,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> tuple[str, str]:
    with _chat(messages, model, timeout, max_tokens, reasoning_effort) as response:
        choice = json.loads(response.read())["choices"][0]
    return choice["message"]["content"].strip(), choice["finish_reason"]


def embed(texts: list[str]) -> np.ndarray:
    with _post(EMBED_BASE_URL + "/api/embed", {"model": EMBED_MODEL, "input": texts}, timeout=600) as response:
        return np.asarray(json.loads(response.read())["embeddings"], dtype=np.float32)


def model_digest(name: str) -> str:
    with urllib.request.urlopen(EMBED_BASE_URL + "/api/tags", timeout=30) as response:
        models = json.loads(response.read())["models"]
    for item in models:
        if item["name"] in (name, name + ":latest"):
            return item["digest"]
    raise RuntimeError(f"model {name} is not on {EMBED_BASE_URL}")
