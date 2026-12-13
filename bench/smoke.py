#!/usr/bin/env python3
"""(copy of gfx-build/pp-tune/smoke.py, server from env URL/MODEL) Functional smoke test of the agent profile: tool call parsing (qwen3_coder), reasoning split
(qwen3), plain chat in English/German/Arabic. Exit 1 on any failure."""
import json
import sys
import urllib.request

import os
URL = os.environ.get("URL", "http://localhost:8000").rstrip("/") + "/v1/chat/completions"
MODEL = os.environ.get("MODEL", "qwen3.8-27b")


def chat(body):
    body = {"model": MODEL, **body}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]


ok = True
tools = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file from the workspace",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
c = chat({"messages": [{"role": "user", "content": "Open src/main.py and tell me what it does."}], "tools": tools,
          "max_tokens": 512, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
tc = c["message"].get("tool_calls") or []
good = c["finish_reason"] == "tool_calls" and tc and tc[0]["function"]["name"] == "read_file" \
    and json.loads(tc[0]["function"]["arguments"]).get("path", "").endswith("main.py")
ok &= bool(good)
print(f"tool call: {'OK' if good else 'FAIL'} finish={c['finish_reason']} calls={[(t['function']['name'], t['function']['arguments']) for t in tc]}")

c = chat({"messages": [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}],
          "max_tokens": 2048, "temperature": 0, "chat_template_kwargs": {"enable_thinking": True}})
m = c["message"]
rc = m.get("reasoning_content") or m.get("reasoning") or ""
good = "391" in (m.get("content") or "") and len(rc) > 0 and "<think>" not in (m.get("content") or "")
ok &= good
print(f"reasoning split: {'OK' if good else 'FAIL'} content={m.get('content')!r} reasoning_chars={len(rc)}")

for lang, q, want in (("en", "Name the capital of Austria in one word.", "Vienna"),
                      ("de", "Wie heißt die Hauptstadt von Österreich? Antworte mit einem Wort.", "Wien"),
                      ("ar", "ما هي عاصمة النمسا؟ أجب بكلمة واحدة.", "فيينا")):
    c = chat({"messages": [{"role": "user", "content": q}], "max_tokens": 32, "temperature": 0,
              "chat_template_kwargs": {"enable_thinking": False}})
    t = c["message"]["content"] or ""
    good = want in t
    ok &= good
    print(f"chat {lang}: {'OK' if good else 'FAIL'} {t!r}")
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
