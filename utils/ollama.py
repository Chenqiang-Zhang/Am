import json
import urllib.request


def complete_json(
    base_url: str, model: str, messages: list[dict], schema: dict, timeout: float, max_tokens: int
) -> dict:
    """One chat call to an Ollama server, with the JSON schema as the output format (temperature 0, seed 0, no
    thinking): the parsed JSON, or {} when the output is no JSON. `timeout` is the socket's, in seconds. `max_tokens`
    caps the output, as a model now and then goes on for ever inside a string."""
    body = {
        "model": model,
        "messages": messages,
        "format": schema,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": 0, "num_predict": max_tokens},
    }
    request = urllib.request.Request(
        base_url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content = json.loads(response.read())["message"]["content"]
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {}
