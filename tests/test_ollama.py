import io
import json

import pytest

from utils import ollama


@pytest.mark.parametrize("content, parsed", [('{"walk": 1}', {"walk": 1}), ('{"taste": "cut o', {}), ("", {})])
def test_an_answer_that_is_no_json_is_empty(monkeypatch, content, parsed):
    sent = []

    def urlopen(request, timeout):
        sent.append((request.full_url, timeout, json.loads(request.data)))
        return io.BytesIO(json.dumps({"message": {"content": content}}).encode())

    monkeypatch.setattr(ollama.urllib.request, "urlopen", urlopen)
    messages, schema = [{"role": "user", "content": "?"}], {"type": "object"}
    assert ollama.complete_json("http://ollama:11434", "some-model", messages, schema, 45, 512) == parsed

    [(url, timeout, body)] = sent
    assert (url, timeout) == ("http://ollama:11434/api/chat", 45)
    assert (body["model"], body["messages"], body["format"]) == ("some-model", messages, schema)
    assert body["options"] == {"temperature": 0, "seed": 0, "num_predict": 512}
