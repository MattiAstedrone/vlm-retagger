"""The model client: an OpenAI-compatible /v1/chat/completions server (D1) that enforces prompt.SCHEMA. Environment:
MODEL_URL (default http://127.0.0.1:8095), MODEL_NAME (glimmer), MODEL_KWARGS (chat_template_kwargs as JSON, default
{"reasoning_strength": "low"}), MODEL_EXTRA (more top-level request fields as JSON, such as Ollama's
{"reasoning_effort": "none"}; the request's own fields win over them)."""
import base64, concurrent.futures as cf, json, os, struct, time, urllib.request, zlib
from .prompt import SCHEMA

URL = os.environ.get("MODEL_URL", "http://127.0.0.1:8095")
NAME = os.environ.get("MODEL_NAME", "glimmer")
KWARGS = json.loads(os.environ.get("MODEL_KWARGS", '{"reasoning_strength": "low"}'))
EXTRA = json.loads(os.environ.get("MODEL_EXTRA", "{}"))
READY_ROUNDS = 20   # rounds of pings before a server counts as not ready: fewer gives up on a slow load
READY_WAIT = 3      # seconds after a round that came back wrong: less only adds pings to a server still loading


def _png(w, h, rgb):
    """A w x h PNG of one colour."""
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\0" + bytes(rgb) * w) * h)) + chunk(b"IEND", b""))


PING_IMAGE = base64.b64encode(_png(64, 64, (220, 30, 30))).decode()
PING_SCHEMA = {"type": "object", "properties": {"colour": {"type": "string"}, "sum": {"type": "integer"}},
               "required": ["colour", "sum"], "additionalProperties": False}


def up():
    """True if GET /v1/models answers 200 within 5 s."""
    try:
        with urllib.request.urlopen(URL + "/v1/models", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def _chat(text, images, schema, max_tokens, timeout):
    """POSTs the text and data-URL images at temperature 0 with schema as the response format: (the reply text, and
    why the server ended it with how many tokens it made, if not at the reply's end)."""
    body = {**EXTRA, "model": NAME, "temperature": 0, "max_tokens": max_tokens, "chat_template_kwargs": KWARGS,
            "response_format": {"type": "json_schema", "json_schema": {"name": "photo", "schema": schema}},
            "messages": [{"role": "user", "content": [{"type": "text", "text": text}] + [
                {"type": "image_url", "image_url": {"url": url}} for url in images]}]}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    c = d["choices"][0]
    end = c.get("finish_reason")
    return c["message"].get("content") or "", (f"{end}, {(d.get('usage') or {}).get('completion_tokens')} tokens"
                                               if end not in (None, "stop") else "")


def _json(content):
    """The JSON object in a reply, or None."""
    try:
        return json.loads(content[content.find("{"):content.rfind("}") + 1])
    except ValueError:
        return None


def ask(text, images_b64):
    """Sends the text and base64 JPEGs at temperature 0 with SCHEMA as the response format: (answer dict, or None if
    the reply holds no JSON object; the raw reply, after "[finish_reason: length, 3000 tokens] " when the server ended
    it for another reason than its end; seconds). Raises on network or HTTP errors and after 600 s."""
    t = time.time()
    content, end = _chat(text, ["data:image/jpeg;base64," + b for b in images_b64], SCHEMA, 3000, 600)
    return _json(content), f"[finish_reason: {end}] {content}" if end else content, round(time.time() - t, 2)


def ping():
    """One check request: a red square and "2 + 3". True if the reply's JSON names red and 5; False on a wrong or
    broken reply or any error."""
    try:
        a = _json(_chat('What colour is this image, and what is 2 + 3? Answer as JSON: {"colour": "...", "sum": n}.',
                        ["data:image/png;base64," + PING_IMAGE], PING_SCHEMA, 2000, 120)[0])   # room for reasoning
        return isinstance(a, dict) and "red" in str(a.get("colour")).lower() and a.get("sum") == 5
    except Exception:
        return False


def ready(n=1):
    """Sends n pings at once, round after round, until two rounds in a row all come back right: True. False after
    READY_ROUNDS rounds, READY_WAIT s after each wrong one."""
    good = 0
    with cf.ThreadPoolExecutor(n) as pool:
        for _ in range(READY_ROUNDS):
            good = good + 1 if all([*pool.map(lambda _: ping(), range(n))]) else 0   # a round ends with its last ping
            if good == 2:
                return True
            if not good:
                time.sleep(READY_WAIT)
    return False
