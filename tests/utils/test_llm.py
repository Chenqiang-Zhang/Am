import io
import json

import pytest

from utils import llm

MESSAGES = [{"role": "user", "content": "?"}]
SCHEMA = {"type": "object"}


def answer_with(monkeypatch, raw):
    sent = []

    def fake_post(url, body, timeout):
        sent.append((url, timeout, body))
        return io.BytesIO(raw)

    monkeypatch.setattr(llm, "_post", fake_post)
    return sent


def chat_answer(content):
    return json.dumps({"choices": [{"message": {"content": content}}]}).encode()


def test_complete_json_sends_the_model_and_the_schema(monkeypatch):
    sent = answer_with(monkeypatch, chat_answer('{"a": 1}'))
    answer = llm.complete_json(MESSAGES, SCHEMA, model="m", timeout=60, max_tokens=512)
    assert answer == {"a": 1}

    [(url, timeout, body)] = sent
    assert (url, timeout) == (llm.LLM_BASE_URL + "/v1/chat/completions", 60)
    assert body == {
        "model": "m",
        "messages": MESSAGES,
        "temperature": 0,
        "seed": 0,
        "stream": False,
        "reasoning_effort": "none",
        "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": SCHEMA}},
        "max_tokens": 512,
    }


def test_without_a_schema_the_model_writes_any_json(monkeypatch):
    sent = answer_with(monkeypatch, chat_answer("{}"))
    llm.complete_json(MESSAGES, None, "m", reasoning_effort=None)
    body = sent[0][2]
    assert body["response_format"] == {"type": "json_object"}
    assert "max_tokens" not in body
    assert "reasoning_effort" not in body


@pytest.mark.parametrize("content", ['{"taste": "cut o', ""])
def test_an_answer_that_is_no_json_is_empty(monkeypatch, content):
    answer_with(monkeypatch, chat_answer(content))
    assert llm.complete_json(MESSAGES, SCHEMA, "m") == {}


def test_stream_json_gives_the_pieces(monkeypatch):
    lines = [
        'data: {"choices": [{"delta": {"role": "assistant", "content": ""}}]}',
        "",
        'data: {"choices": [{"delta": {"content": "{\\"a\\""}}]}',
        'data: {"choices": [{"delta": {"content": ": 1}"}}]}',
        'data: {"choices": []}',
        "data: [DONE]",
    ]
    sent = answer_with(monkeypatch, "\n".join(lines).encode())
    assert "".join(llm.stream_json(MESSAGES, SCHEMA, "m")) == '{"a": 1}'
    assert sent[0][2]["stream"] is True


def test_complete_text_returns_the_text_and_why_it_ended(monkeypatch):
    choice = {"message": {"content": " hello "}, "finish_reason": "stop"}
    sent = answer_with(monkeypatch, json.dumps({"choices": [choice]}).encode())
    assert llm.complete_text(MESSAGES, "m", max_tokens=8) == ("hello", "stop")
    assert "response_format" not in sent[0][2]
