"""The small language model behind the chat, running privately on this computer.

It is llama.cpp's `llama-server` with Qwen3-4B, started the first time someone uses the chat and
reachable only from this machine. After a few idle minutes it frees its memory by itself. Nothing a
visitor types is sent to any outside company.

In the chat the model never decides whether something is true (see chat.py): it understands the message
and puts the evidence into words. Everything still works, in plainer words, when it is missing or busy.
With our trained add-on switched on, for single requests only, it is the judge of judge.py.

Settings (backend/.env): CHAT_LLM=0 switches it off, CHAT_LLM_MODEL points at another .gguf file,
JUDGE_ADDON at the trained add-on.
"""
import atexit
import json
import logging
import math
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)
MODEL = Path(__file__).with_name("llm_models") / "Qwen3-4B-Q4_K_M.gguf"
if os.getenv("CHAT_LLM_MODEL"):
    MODEL = (Path(__file__).parent / os.environ["CHAT_LLM_MODEL"]).resolve()
ADDON = (Path(__file__).parent / os.environ["JUDGE_ADDON"]).resolve() if os.getenv("JUDGE_ADDON") else None
ENABLED = os.getenv("CHAT_LLM", "1") != "0"
CONTEXT = 4096            # tokens: enough for a few turns and the quotes, small enough for 8 GB
SLEEP_AFTER = int(os.getenv("CHAT_LLM_SLEEP", "180"))   # idle seconds before its memory is freed
START_TIMEOUT = 60
WAIT_FOR_TURN = 25        # one answer at a time; others wait this long, then get the plain answer
RETRY_AFTER_FAILURE = 300


class Unavailable(Exception):
    """The language model is missing, still starting, busy or failed."""


_process = None
_address = None
_headers = {}
_failed_at = 0.0
_start_lock = threading.Lock()
_turn = threading.Lock()


def _program():
    # The live service has a short PATH, so Homebrew's folder is looked up by name.
    return shutil.which("llama-server") or next(
        (path for path in ("/opt/homebrew/bin/llama-server", "/usr/local/bin/llama-server") if os.access(path, os.X_OK)), None)


def installed():
    return ENABLED and MODEL.exists() and _program() is not None


def can_judge():
    return ADDON is not None and ADDON.exists() and installed()


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def stop():
    global _process
    process, _process = _process, None
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()


atexit.register(stop)


def _start():
    global _process, _address, _headers, _failed_at
    with _start_lock:
        if _process and _process.poll() is None:
            return
        if not installed():
            raise Unavailable("not installed")
        if time.time() - _failed_at < RETRY_AFTER_FAILURE:
            raise Unavailable("failed a moment ago")
        port, key = _free_port(), secrets.token_urlsafe(24)
        _process = subprocess.Popen(
            [_program(), "-m", str(MODEL), "--host", "127.0.0.1", "--port", str(port), "-c", str(CONTEXT), "-np", "1",
             "--reasoning", "off", "--no-ui", "--cache-ram", "0", "--sleep-idle-seconds", str(SLEEP_AFTER),
             *(["--lora-scaled", f"{ADDON}:0"] if can_judge() else [])],      # loaded, but off unless a request asks for it
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "LLAMA_API_KEY": key})
        _address, _headers = f"http://127.0.0.1:{port}", {"Authorization": f"Bearer {key}"}
        deadline = time.time() + START_TIMEOUT
        while time.time() < deadline and _process.poll() is None:
            try:
                if httpx.get(f"{_address}/health", headers=_headers, timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.3)
        _failed_at = time.time()
        stop()
        raise Unavailable("did not start")


def ask(messages, schema=None, max_tokens=220, timeout=45):
    """The model's reply to chat messages: text, or a dict when a JSON schema is given."""
    if not _turn.acquire(timeout=WAIT_FOR_TURN):
        raise Unavailable("busy")
    try:
        _start()
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "seed": 1}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
        reply = httpx.post(f"{_address}/v1/chat/completions", json=body, headers=_headers, timeout=timeout)
        reply.raise_for_status()
        choice = reply.json()["choices"][0]
        text = (choice["message"].get("content") or "").strip()
        if schema:
            return json.loads(text)
        if not text or choice.get("finish_reason") == "length":
            raise Unavailable("the reply was cut off")
        return text
    except (httpx.HTTPError, ValueError, KeyError, IndexError, OSError) as error:
        logger.warning("The language model failed (%s)", type(error).__name__)
        raise Unavailable(type(error).__name__) from error
    finally:
        _turn.release()


def chances(prompt, words, timeout=20):
    """{word: chance that the judge's one-word answer is that word}, with the trained add-on switched on."""
    began = time.monotonic()
    if not _turn.acquire(timeout=timeout):
        raise Unavailable("busy")
    try:
        _start()
        reply = httpx.post(f"{_address}/completion", headers=_headers, json={
            "prompt": prompt, "n_predict": 1, "temperature": 0, "n_probs": 40, "lora": [{"id": 0, "scale": 1.0}]},
            timeout=max(1, timeout - (time.monotonic() - began)))
        reply.raise_for_status()
        first = reply.json()["completion_probabilities"][0]["top_logprobs"]
        found = {item["token"]: math.exp(item["logprob"]) for item in first}
        total = sum(found.get(word, 0.0) for word in words)
        if total < 0.5:      # it wanted to say something else
            raise Unavailable("no clear answer")
        return {word: found.get(word, 0.0) / total for word in words}
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, OSError) as error:
        logger.warning("The judge failed (%s)", type(error).__name__)
        raise Unavailable(type(error).__name__) from error
    finally:
        _turn.release()
