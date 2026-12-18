"""Check schema order and consecutive independent requests on a local server."""
import argparse
import json
import urllib.request


def check(url, model, keys):
    schema = {
        "type": "object",
        "properties": {key: {"type": "string", "enum": [key]} for key in keys},
        "required": keys,
        "additionalProperties": False,
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Return JSON with fields " + ", ".join(keys)}],
        "temperature": 0,
        "max_tokens": 96,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "check", "strict": True, "schema": schema}},
    }
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as response:
        choice = json.load(response)["choices"][0]
    result = json.loads(choice["message"]["content"])
    assert choice["finish_reason"] == "stop", choice["finish_reason"]
    assert list(result.items()) == [(key, key) for key in keys], result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    url = args.url.rstrip("/")
    with urllib.request.urlopen(url + "/v1/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]
    for keys in (["verdict", "reason"], ["alpha", "beta"], ["verdict", "reason"]):
        check(url, model, keys)
