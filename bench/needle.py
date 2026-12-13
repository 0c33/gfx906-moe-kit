#!/usr/bin/env python3
"""Needle check at a fixed prompt length: a fact placed at a given depth of the fixed prompt (prompts/pN.json),
asked about at the end. Same request for every engine; prints PASS/FAIL, TTFT and the answer.
Streamed, with the cards watched: at ABORT_C (default 78) on any sensor the request is dropped (the engine cancels it)
and the check reports ABORTED, so a long read at a fixed power cap never reaches the 80 C watchdog that would kill
the server.  PREREAD=k (vLLM): first read the prompt's first (k-1)/k, 1/k at a time, as raw hand-templated
/v1/completions requests (exact token prefixes of the chat render, as abbench SEG_API=completions), cooling to 50 C
in between, so the chat request itself reads only the last part.  Usage: needle.py <url> <model> <N> [depth 0..1]
"""
import glob
import json
import os
import sys
import threading
import time
import urllib.request

url, model, n = sys.argv[1].rstrip("/"), sys.argv[2], int(sys.argv[3])
depth = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
ABORT_C = float(os.environ.get("ABORT_C", "78"))
text = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", f"p{n}.json")))["text"]
body_end = text.rfind("\n\n---\nTask:")
code = text[:body_end]
cut = code.find("\n", int(len(code) * depth)) + 1
needle = "# NOTE: the deployment passphrase for the staging cluster is TANGERINE-4721-VELVET.\n"
prompt = code[:cut] + needle + code[cut:] + ("\n\n---\nQuestion: somewhere in the code above there is a comment with the "
                                             "deployment passphrase for the staging cluster. What is it? Answer with "
                                             "the passphrase only.")
body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 40, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
SENSORS = glob.glob("/sys/class/drm/card[01]/device/hwmon/hwmon*/temp[123]_input")
state = {"resp": None, "hot": None}


def watch():
    while True:
        t = max(int(open(s).read()) / 1000 for s in SENSORS)
        if t >= ABORT_C:
            state["hot"] = t
            if state["resp"] is not None:
                state["resp"].close()
            return
        time.sleep(0.5)


def hottest():
    return max(int(open(s).read()) / 1000 for s in SENSORS)


PREREAD = int(os.environ.get("PREREAD", "1"))
for k in range(1, PREREAD):
    c = prompt.find("\n", len(prompt) * k // PREREAD)
    while 0 < c < len(prompt) - 1 and prompt[c + 1].isspace():
        c = prompt.find("\n", c + 1)
    while hottest() >= 50:
        time.sleep(2)
    pre = {"model": model, "prompt": "<|im_start|>user\n" + prompt[:c + 1], "max_tokens": 1, "temperature": 0}
    t1 = time.time()
    urllib.request.urlopen(urllib.request.Request(f"{url}/v1/completions", data=json.dumps(pre).encode(),
                                                  headers={"Content-Type": "application/json"}), timeout=7200).read()
    print(f"  pre-read {k}/{PREREAD}: {time.time() - t1:.1f} s, hottest {hottest():.0f} C", flush=True)
while PREREAD > 1 and hottest() >= 50:
    time.sleep(2)
threading.Thread(target=watch, daemon=True).start()
t0 = time.time()
req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
ans, usage = "", {}
try:
    with urllib.request.urlopen(req, timeout=7200) as r:
        state["resp"] = r
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:].strip())
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                ans += (ch.get("delta") or {}).get("content") or ""
except Exception as e:  # the watcher closed the stream
    if state["hot"] is None:
        raise
if state["hot"] is not None and not ans:
    print(f"needle {n} @ {depth:.2f}: ABORTED at {state['hot']:.0f} C after {time.time() - t0:.0f} s (thermal guard)", flush=True)
    sys.exit(3)
ok = "TANGERINE-4721-VELVET" in ans
print(f"needle {n} @ {depth:.2f}: {'PASS' if ok else 'FAIL'}  prompt {usage.get('prompt_tokens')} tok, "
      f"{time.time() - t0:.1f} s, answer {ans.strip()[:80]!r}", flush=True)
sys.exit(0 if ok else 1)
