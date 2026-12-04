"""Cached, rate-limited SEC EDGAR client. Responses are gzipped under data/cache/sec/."""
import gzip
import json
import os
import threading
import time
from pathlib import Path

import requests

CACHE_DIR = Path("data/cache/sec")
# SEC asks for a descriptive User-Agent with a contact; override with SEC_USER_AGENT.
USER_AGENT = os.environ.get("SEC_USER_AGENT", "TechHaven-Stability-Platform contact@techhaven.io")
MIN_INTERVAL = 1 / 7  # shared across threads; stays under the 8 req/s ceiling

_lock = threading.Lock()
_next_slot = 0.0
_local = threading.local()


def _wait_turn():
    global _next_slot
    with _lock:
        now = time.monotonic()
        slot = max(now, _next_slot)
        _next_slot = slot + MIN_INTERVAL
    time.sleep(max(0.0, slot - now))


def get_json(url, cache_name):
    """Return parsed JSON, or None for a 404. Raises if retries are exhausted."""
    path = CACHE_DIR / f"{cache_name}.gz"
    if path.exists():
        return json.loads(gzip.decompress(path.read_bytes()))
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})

    for attempt in range(6):
        _wait_turn()
        try:
            resp = _local.session.get(url, timeout=30)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if resp.status_code == 200:
            data = resp.json()
            body = resp.content
        elif resp.status_code == 404:
            data, body = None, b"null"
        elif resp.status_code == 403:
            raise RuntimeError(f"SEC refused the request (403): {url}")
        else:
            time.sleep(2 ** attempt)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(body))
        tmp.replace(path)
        return data
    raise RuntimeError(f"Gave up after retries: {url}")
