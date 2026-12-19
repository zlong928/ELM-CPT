import os, json, time, urllib.request
from typing import Dict, Any, Tuple


def slot():
    return dict(
        model=os.environ["QWEN_MODEL"],
        endpoint=os.environ["QWEN_ENDPOINT"],
        api_key=os.environ["QWEN_API_KEY"],
    )


def call_llm(
    prompt, slot: Dict[str, Any], user_msg: str, max_tokens: int = 1400
) -> Tuple[bool, str, float, Dict[str, Any]]:
    t0 = time.time()
    payload = {
        "model": slot["model"],
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.30,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        slot["endpoint"],
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {slot.get('api_key', 'EMPTY')}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=slot.get("timeout", 240)) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"].get("content") or ""
        usage = body.get("usage") or {}
        return True, content, round(time.time() - t0, 2), usage
    except Exception as e:
        return False, str(e), round(time.time() - t0, 2), {}


def workers(count):
    """Allow independent endpoints without storing credentials on disk."""

    def setting(key, i):
        return os.getenv(f"{key}_{i}") or os.environ[key]

    if count < 1:
        raise ValueError("WORKERS must be positive")
    return [
        dict(
            model=setting("QWEN_MODEL", i),
            endpoint=setting("QWEN_ENDPOINT", i),
            api_key=setting("QWEN_API_KEY", i),
        )
        for i in range(count)
    ]
