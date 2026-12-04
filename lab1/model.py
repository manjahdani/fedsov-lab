"""Lab 1 - how a site asks its own model server (vLLM or Ollama, OpenAI-compatible)."""
import json
import urllib.request

JSON_TYPE = {"text": {"type": "string"}, "name": {"type": "string"},
             "names": {"type": "array", "items": {"type": "string"}}}


def ask_model(url: str, model: str, prompt: str, questions: dict) -> str:
    schema = {"type": "object", "properties": {k: JSON_TYPE[kind] for k, (_, kind) in questions.items()},
              "required": list(questions)}
    body = {"model": model, "temperature": 0, "max_tokens": 500, "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "answers", "schema": schema}}}
    request = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request))["choices"][0]["message"]["content"]
