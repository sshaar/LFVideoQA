"""The tool cache: atomic writes, tolerant reads (2026-09-10)."""

import json
import threading

from lfvqa.common import toolcache as tc


def test_put_is_atomic_and_get_survives_a_corrupt_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(tc, "_DISABLED", False)
    payload = {"tool": "browse_timeline", "film_id": "x", "args": {}}
    tc.put("tool/browse", payload, {"segments": [1, 2, 3]})
    assert tc.get("tool/browse", payload) == {"segments": [1, 2, 3]}
    assert not list(tmp_path.rglob("*.tmp"))                    # no temp file left behind
    p = tc.cache_path("tool/browse", payload)
    p.write_text(p.read_text() + p.read_text())                  # what interleaved writers left
    assert tc.get("tool/browse", payload) is None                # a miss, not an exception
    assert not p.exists()                                        # and gone, so it gets rewritten


def test_concurrent_writers_of_one_key_leave_a_whole_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(tc, "_DISABLED", False)
    payload = {"k": 1}
    big = {"segments": [{"description": "x" * 2000, "i": i} for i in range(12)]}

    def writer(i):
        for _ in range(20):
            tc.put("tool/t", payload, dict(big, writer=i))

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
    for t in threads: t.start()
    for t in threads: t.join()
    got = tc.get("tool/t", payload)
    assert got is not None and len(got["segments"]) == 12 and got["writer"] in range(8)
    assert json.loads(tc.cache_path("tool/t", payload).read_text()) == got
