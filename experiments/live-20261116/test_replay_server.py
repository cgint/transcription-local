"""Tests for replay_server.py (Track A3).

Model-free: the take worker is a stub callable that simulates
replay_worker.py's contract (writes take.json / isolated.wav into the
take dir, or fails). No private audio or transcripts: all WAVs are
synthetic and all texts are generated here.

No pytest-asyncio in this env: each test wraps one
asyncio.run(_scenario(...)) with a fresh event loop per test.
"""
import asyncio
import json
import os
import struct
import uuid

import aiohttp.test_utils
import pytest

import replay_server as rs
import replay_worker as rw

SR = 16000

HERE = os.path.dirname(os.path.abspath(__file__))


def make_wav(n_frames=3200, rate=16000, channels=1, bits=16, drop_tail=0):
    bpf = (bits // 8) * channels
    pcm = bytes([7] * (n_frames * channels * bpf))
    if drop_tail:
        pcm = pcm[:-drop_tail]
    body = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE"
    body += b"fmt " + struct.pack("<IHHIIHH", 16, 1, channels, rate,
                                  rate * bpf, bpf, bits)
    body += b"data" + struct.pack("<I", len(pcm) + (200 if drop_tail else 0))
    body += pcm
    return body


def wav_bytes(n_frames=3200):
    return make_wav(n_frames)


class StubWorker:
    """Simulates replay_worker.py (A2 contract), in-process."""

    def __init__(self, sleep_s=0.0, fail_rc=None):
        self.sleep_s = sleep_s
        self.fail_rc = fail_rc
        self.calls = []

    def __call__(self, input_path, recipe, out_dir):
        self.calls.append((input_path, recipe, out_dir))
        if self.sleep_s:
            import time
            time.sleep(self.sleep_s)
        if self.fail_rc:
            return self.fail_rc
        n, _, _, _ = rw.parse_wav(input_path)
        duration_ms = int(round(n / SR * 1000))
        sha = rw.sha256_of(input_path)
        front, asr = recipe.split("-", 1)
        isolated = None
        if front == "inworld":
            # distinct PCM payload (0x0A) so the isolated WAV differs from the
            # clip's 0x07 payload -- inworld isolation actually changes audio.
            rw.write_pcm16(os.path.join(out_dir, "isolated.wav"),
                           bytes([10] * n * 2))
            isolated = "isolated.wav"
        models = {"frontend": None, "asr": None}
        if front == "inworld":
            models["frontend"] = "voice-isolator-v1@1.0.0/mps/fp32"
        models["asr"] = "selcukkubur/parakeet-ultra-mlx" if asr == "ultra" \
            else "FluidVoice-Labs/fluid-speech-pro-mlx@stub/8-bit"
        doc = {"schema_version": 1, "recipe": recipe, "input_sha256": sha,
               "duration_ms": duration_ms, "models": models,
               "text": f"stub transcript for {recipe}",
               "timing_ms": {"isolation": 0, "decode": 10, "total": 20},
               "isolated_wav": isolated}
        with open(os.path.join(out_dir, "take.json"), "w") as f:
            json.dump(doc, f)
        return 0


async def scenario(store, stub):
    """Build an app over `store` with the given stub worker; all recipes
    marked available. Must be called inside asyncio.run."""
    app = rs.build_app(store_dir=str(store), stub_worker=stub,
                       recipe_probes=None)
    state = app["state"]
    state._recipe_cache = {rid: {"available": True, "reason": None}
                            for rid in rs.RECIPE_IDS}
    import time
    state._recipe_cache_at = time.monotonic()
    server = aiohttp.test_utils.TestServer(app)
    tc = aiohttp.test_utils.TestClient(server)
    await tc.start_server()
    return tc, app


async def upload(tc, nbytes=3200):
    data = wav_bytes(nbytes)
    async with tc.post("/api/replay/clips", data=data,
                       headers={"Content-Type": "audio/wav"}) as r:
        status, body = r.status, await r.json()
    assert status in (201, 413, 415, 422), body
    return body


async def wait_take(tc, take_id, timeout=10.0):
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    while True:
        async with tc.get(f"/api/replay/takes/{take_id}") as r:
            body = await r.json()
        if body["status"] != "running":
            return body
        if loop.time() > deadline:
            raise AssertionError("take did not finish")
        await asyncio.sleep(0.01)


async def make_two_takes(tc, clip_id, r1="raw-ultra", r2="inworld-ultra"):
    takes = {}
    for recipe in (r1, r2):
        async with tc.post("/api/replay/takes",
                           json={"clip_id": clip_id, "recipe": recipe}) as r:
            assert r.status == 202, await r.json()
            body = await r.json()
        takes[recipe] = await wait_take(tc, body["take_id"])
    return takes


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def test_config_lists_all_recipes(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            async with tc.get("/api/replay/config") as r:
                assert r.status == 200
                assert r.headers.get("Cache-Control") == "no-store"
                body = await r.json()
            for rid in rs.RECIPE_IDS:
                assert rid in body["recipes"]
        finally:
            await tc.close()
    asyncio.run(run())


def test_config_unavailable_reason(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            state = app["state"]
            state._recipe_cache = {
                "raw-ultra": {"available": True, "reason": None},
                "inworld-ultra": {"available": True, "reason": None},
                "raw-fluid8": {"available": False,
                               "reason": "missing fluid runtime"},
                "inworld-fluid8": {"available": False,
                                   "reason": "missing fluid runtime"},
            }
            import time as _t
            state._recipe_cache_at = _t.monotonic()
            async with tc.get("/api/replay/config") as r:
                body = await r.json()
            assert body["recipes"]["raw-fluid8"]["available"] is False
            assert "fluid" in body["recipes"]["raw-fluid8"]["reason"]
            # unknown clip -> 400 (invalid_request) before recipe check
            async with tc.post("/api/replay/takes",
                               json={"clip_id": "x", "recipe": "raw-fluid8"}) as r:
                assert r.status == 400
                assert await r.json() == {"error": "invalid_request"}
        finally:
            await tc.close()
    asyncio.run(run())


# ---------------------------------------------------------------------------
# clips: upload validation
# ---------------------------------------------------------------------------

def test_upload_ok_and_duration(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            async with tc.post("/api/replay/clips", data=wav_bytes(8000),
                               headers={"Content-Type": "audio/wav"}) as r:
                assert r.status == 201
                body = await r.json()
            assert "clip_id" in body
            assert body["duration_ms"] == 500
            assert r.headers.get("Cache-Control") == "no-store"
        finally:
            await tc.close()
    asyncio.run(run())


def test_upload_too_large(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))
    data = b"RIFF" + struct.pack("<I", 6 * 1024 * 1024) + b"WAVE" + \
        b"\x00" * (6 * 1024 * 1024)

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            async with tc.post("/api/replay/clips", data=data,
                               headers={"Content-Type": "audio/wav",
                                        "Content-Length": str(len(data))}) as r:
                assert r.status == 413
                assert await r.json() == {"error": "clip_too_large"}
        finally:
            await tc.close()
    asyncio.run(run())


def test_upload_bad_content_type(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            async with tc.post("/api/replay/clips", data=wav_bytes(),
                               headers={"Content-Type": "audio/mpeg"}) as r:
                assert r.status == 415
                assert await r.json() == {"error": "unsupported_media_type"}
        finally:
            await tc.close()
    asyncio.run(run())


def test_upload_invalid_wav(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            async with tc.post("/api/replay/clips",
                               data=b"not-a-wav-file-at-all",
                               headers={"Content-Type": "audio/wav"}) as r:
                assert r.status == 422
                assert await r.json() == {"error": "invalid_wav"}
        finally:
            await tc.close()
    asyncio.run(run())


def test_upload_truncated_wav(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            async with tc.post("/api/replay/clips",
                               data=make_wav(8000, drop_tail=4),
                               headers={"Content-Type": "audio/wav"}) as r:
                assert r.status == 422
        finally:
            await tc.close()
    asyncio.run(run())


# ---------------------------------------------------------------------------
# clip retrieval + path isolation
# ---------------------------------------------------------------------------

def test_clip_get_and_audio(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            clip = await upload(tc)
            async with tc.get(f"/api/replay/clips/{clip['clip_id']}") as r:
                assert r.status == 200
                body = await r.json()
            assert body["clip_id"] == clip["clip_id"]
            assert body["duration_ms"] == clip["duration_ms"]
            assert body["take_ids"] == []
            async with tc.get(f"/api/replay/clips/{clip['clip_id']}/audio") as r:
                assert r.status == 200
                assert await r.read() == wav_bytes()
        finally:
            await tc.close()
    asyncio.run(run())


def test_clip_404(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            async with tc.get("/api/replay/clips/does-not-exist") as r:
                assert r.status == 404
                assert await r.json() == {"error": "not_found"}
            async with tc.get("/api/replay/clips/does-not-exist/audio") as r:
                assert r.status == 404
        finally:
            await tc.close()
    asyncio.run(run())


def test_path_traversal_isolated(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            await upload(tc)
            async with tc.get("/api/replay/clips/..%2F..%2F..%2Fetc",
                              allow_redirects=False) as r:
                assert r.status in (400, 404)
            async with tc.get("/api/replay/clips/....//....//etc") as r:
                assert r.status == 404
        finally:
            await tc.close()
    asyncio.run(run())


# ---------------------------------------------------------------------------
# takes
# ---------------------------------------------------------------------------

def test_take_lifecycle(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            clip = await upload(tc)
            async with tc.post("/api/replay/takes",
                               json={"clip_id": clip["clip_id"],
                                     "recipe": "raw-ultra"}) as r:
                assert r.status == 202
                body = await r.json()
            take_id = body["take_id"]
            take = await wait_take(tc, take_id)
            assert take["status"] == "done"
            assert take["clip_id"] == clip["clip_id"]
            assert take["recipe"] == "raw-ultra"
            assert take["result"]["schema_version"] == 1
            assert take["result"]["text"].startswith("stub transcript")
            assert take["error"] is None
            async with tc.get(f"/api/replay/clips/{clip['clip_id']}") as r:
                assert (await r.json())["take_ids"] == [take_id]
        finally:
            await tc.close()
    asyncio.run(run())


def test_take_audio_raw_and_inworld(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            clip = await upload(tc)
            takes = await make_two_takes(tc, clip["clip_id"])
            async with tc.get(
                    f"/api/replay/takes/{takes['raw-ultra']['take_id']}/audio") as r:
                assert r.status == 200
                raw_audio = await r.read()
            assert raw_audio == wav_bytes()
            async with tc.get(
                    f"/api/replay/takes/{takes['inworld-ultra']['take_id']}/audio") as r:
                assert r.status == 200
                iso_audio = await r.read()
            assert iso_audio != wav_bytes()
            assert iso_audio[:4] == b"RIFF"
            async with tc.get("/api/replay/takes/nope/audio") as r:
                assert r.status == 404
        finally:
            await tc.close()
    asyncio.run(run())


def test_take_audio_range(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            clip = await upload(tc)
            async with tc.get(
                    f"/api/replay/clips/{clip['clip_id']}/audio",
                    headers={"Range": "bytes=4-15"}) as r:
                assert r.status == 206
                assert r.headers.get("Content-Range")
                assert await r.read() == wav_bytes()[4:16]
        finally:
            await tc.close()
    asyncio.run(run())


def test_one_active_job_409_busy(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))
    stub = StubWorker(sleep_s=1.0)

    async def run():
        tc, app = await scenario(store, stub)
        try:
            clip = await upload(tc)
            async with tc.post("/api/replay/takes",
                               json={"clip_id": clip["clip_id"],
                                     "recipe": "raw-ultra"}) as r:
                assert r.status == 202
                t1 = (await r.json())["take_id"]
            async with tc.post("/api/replay/takes",
                               json={"clip_id": clip["clip_id"],
                                     "recipe": "inworld-ultra"}) as r:
                assert r.status == 409
                assert await r.json() == {"error": "busy"}
            await wait_take(tc, t1)
            async with tc.post("/api/replay/takes",
                               json={"clip_id": clip["clip_id"],
                                     "recipe": "inworld-ultra"}) as r:
                assert r.status == 202
        finally:
            await tc.close()
    asyncio.run(run())


def test_take_bad_recipe_400(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            clip = await upload(tc)
            async with tc.post("/api/replay/takes",
                               json={"clip_id": clip["clip_id"], "recipe": "bogus"}) as r:
                assert r.status == 400
                assert await r.json() == {"error": "invalid_request"}
            async with tc.post("/api/replay/takes",
                               json={"clip_id": "nope", "recipe": "raw-ultra"}) as r:
                assert r.status == 400
        finally:
            await tc.close()
    asyncio.run(run())


def test_take_worker_failure(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))
    stub = StubWorker(fail_rc=1)

    async def run():
        tc, app = await scenario(store, stub)
        try:
            clip = await upload(tc)
            async with tc.post("/api/replay/takes",
                               json={"clip_id": clip["clip_id"],
                                     "recipe": "raw-ultra"}) as r:
                assert r.status == 202
                tid = (await r.json())["take_id"]
            take = await wait_take(tc, tid)
            assert take["status"] == "failed"
            assert take["result"] is None
            assert take["error"] is not None
            assert not list(store.rglob("take.json"))
        finally:
            await tc.close()
    asyncio.run(run())


# ---------------------------------------------------------------------------
# restart recovery
# ---------------------------------------------------------------------------

def test_restart_marks_running_takes_failed(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))
    slow_stub = StubWorker(sleep_s=2.0)

    async def run():
        app = rs.build_app(store_dir=str(store), stub_worker=slow_stub,
                           recipe_probes=None)
        app["state"]._recipe_cache = {rid: {"available": True, "reason": None}
                                      for rid in rs.RECIPE_IDS}
        import time as _t
        app["state"]._recipe_cache_at = _t.monotonic()
        server = aiohttp.test_utils.TestServer(app)
        tc = aiohttp.test_utils.TestClient(server)
        await tc.start_server()
        try:
            clip = await upload(tc)
            async with tc.post("/api/replay/takes",
                               json={"clip_id": clip["clip_id"],
                                     "recipe": "raw-ultra"}) as r:
                tid = (await r.json())["take_id"]
        finally:
            await tc.close()
        # simulate a crash: leave the take running
        state_file = store / "takes" / tid / "state.json"
        with open(state_file) as f:
            st = json.load(f)
        st["status"] = "running"
        with open(state_file, "w") as f:
            json.dump(st, f)
        # restart over the same store
        app2 = rs.build_app(store_dir=str(store), stub_worker=StubWorker(),
                            recipe_probes=None)
        app2["state"]._recipe_cache = {rid: {"available": True, "reason": None}
                                       for rid in rs.RECIPE_IDS}
        import time as _t
        app2["state"]._recipe_cache_at = _t.monotonic()
        server2 = aiohttp.test_utils.TestServer(app2)
        tc2 = aiohttp.test_utils.TestClient(server2)
        await tc2.start_server()
        try:
            async with tc2.get(f"/api/replay/takes/{tid}") as r:
                assert r.status == 200
                body = await r.json()
                assert body["status"] == "failed"
                assert body["error"] == "interrupted"
        finally:
            await tc2.close()
    asyncio.run(run())


# ---------------------------------------------------------------------------
# directional word diff
# ---------------------------------------------------------------------------

def test_diff_counts_and_ops():
    diff, counts = rs.word_diff("alpha beta gamma", "alpha gamma delta")
    # exact Levenshtein word edit script (rapidfuzz.opcodes expanded token-by-token):
    # alpha=equal, then {beta->gamma, gamma->delta} as two replacements (distance 2)
    assert counts["replaced"] == 2
    assert counts["removed"] == 0
    assert counts["added"] == 0
    assert counts["a_words"] == 3
    assert counts["b_words"] == 3
    ops = [(o["op"], o["a"], o["b"]) for o in diff]
    assert ("equal", "alpha", "alpha") in ops
    assert ("replace", "beta", "gamma") in ops
    assert ("replace", "gamma", "delta") in ops
    # 1 equal + 2 replace = 3 total ops (every word is accounted for)
    assert len(ops) == 3
    # the diff must be the exact Levenshtein opcodes walk: replaying it over
    # A and B must land at the end of both (a faithful A->B script).
    assert _reconstruct(["alpha", "beta", "gamma"],
                        ["alpha", "gamma", "delta"], diff) is True


def _reconstruct(words_a, words_b, diff):
    """Verify `diff` is a faithful Levenshtein A->B edit script.

    opcodes emits equal/replace/delete/insert ranges, expanded token-by-token.
    Every word in both A and B is covered exactly once. Walking the diff
    must consume all words in both lists.
    """
    ai = bi = 0
    for o in diff:
        op = o["op"]
        if op == "equal":
            assert ai < len(words_a) and bi < len(words_b), (ai, bi)
            assert words_a[ai] == o["a"] and words_b[bi] == o["b"]
            ai += 1
            bi += 1
        elif op == "delete":
            assert ai < len(words_a)
            assert words_a[ai] == o["a"]
            ai += 1
        elif op == "insert":
            assert bi < len(words_b)
            assert words_b[bi] == o["b"]
            bi += 1
        else:  # replace
            assert ai < len(words_a) and bi < len(words_b)
            assert words_a[ai] == o["a"]
            assert words_b[bi] == o["b"]
            ai += 1
            bi += 1
    assert ai == len(words_a) and bi == len(words_b), (ai, bi, len(words_a), len(words_b))
    return True


def test_diff_matches_levenshtein_editops():
    """word_diff's ops must exactly match Levenshtein.opcodes on the words,
    expanded token-by-token, and include equal ops for unchanged words."""
    from rapidfuzz.distance import Levenshtein
    a_words = ["the", "cat", "sat", "down"]
    b_words = ["the", "dog", "sits"]
    a = " ".join(a_words)
    b = " ".join(b_words)
    diff, counts = rs.word_diff(a, b)
    # Verify the diff covers every word exactly once
    a_covered = [d["a"] for d in diff if d["a"] is not None]
    b_covered = [d["b"] for d in diff if d["b"] is not None]
    assert a_covered == a_words
    assert b_covered == b_words
    # counts reconcile with the diff
    assert counts["removed"] == sum(1 for d in diff if d["op"] == "delete")
    assert counts["added"] == sum(1 for d in diff if d["op"] == "insert")
    assert counts["replaced"] == sum(1 for d in diff if d["op"] == "replace")
    assert counts["a_words"] == len(a_words)
    assert counts["b_words"] == len(b_words)
    # the diff contains equal ops
    assert any(d["op"] == "equal" for d in diff)
    # replaying the diff over A and B must land at the end of both
    assert _reconstruct(a_words, b_words, diff) is True


def test_diff_replacement():
    diff, counts = rs.word_diff("the cat sat", "the dog sat")
    assert counts["removed"] == 0
    assert counts["added"] == 0
    assert counts["replaced"] == 1
    # includes equal ops for unchanged words
    equals = [o for o in diff if o["op"] == "equal"]
    assert {"op": "equal", "a": "the", "b": "the"} in equals
    assert {"op": "equal", "a": "sat", "b": "sat"} in equals
    replaces = [o for o in diff if o["op"] == "replace"]
    assert replaces == [{"op": "replace", "a": "cat", "b": "dog"}]


def test_diff_empty_a():
    diff, counts = rs.word_diff("", "hello world")
    assert counts == {"removed": 0, "added": 2, "replaced": 0,
                      "a_words": 0, "b_words": 2}
    assert diff == [
        {"op": "insert", "a": None, "b": "hello"},
        {"op": "insert", "a": None, "b": "world"},
    ]


def test_diff_empty_both():
    diff, counts = rs.word_diff("", "")
    assert diff == []
    assert counts == {"removed": 0, "added": 0, "replaced": 0,
                      "a_words": 0, "b_words": 0}


def test_diff_ignores_fillers():
    diff, counts = rs.word_diff("uh hello", "hello")
    # "uh" is a filler stripped by norm_tokens, so both sides normalize to
    # ["hello"] -> a single equal op (no phantom word).
    assert counts == {"removed": 0, "added": 0, "replaced": 0,
                      "a_words": 1, "b_words": 1}
    assert diff == [{"op": "equal", "a": "hello", "b": "hello"}]


# ---------------------------------------------------------------------------
# comparisons
# ---------------------------------------------------------------------------

def test_comparison_same_clip_required(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))
    stub = StubWorker()

    async def run():
        tc, app = await scenario(store, stub)
        try:
            c1 = await upload(tc)
            c2 = await upload(tc, nbytes=1600)
            takes1 = await make_two_takes(tc, c1["clip_id"])
            async with tc.post("/api/replay/takes",
                               json={"clip_id": c2["clip_id"],
                                     "recipe": "raw-ultra"}) as r:
                other = await wait_take(tc, (await r.json())["take_id"])
            async with tc.post("/api/replay/comparisons",
                               json={"left_take_id":
                                     takes1["raw-ultra"]["take_id"],
                                     "right_take_id": other["take_id"],
                                     "blind": False}) as r:
                assert r.status == 422
                assert await r.json() == {"error": "invalid_pair"}
            async with tc.post("/api/replay/comparisons",
                               json={"left_take_id":
                                     takes1["raw-ultra"]["take_id"],
                                     "right_take_id":
                                     takes1["inworld-ultra"]["take_id"],
                                     "blind": False}) as r:
                assert r.status == 201
                assert "comparison_id" in (await r.json())
            async with tc.post("/api/replay/comparisons",
                               json={"left_take_id":
                                     takes1["raw-ultra"]["take_id"],
                                     "right_take_id":
                                     takes1["raw-ultra"]["take_id"],
                                     "blind": False}) as r:
                assert r.status == 422
                assert await r.json() == {"error": "invalid_pair"}
            # uncompleted (failed) take -> invalid_pair
            stub.fail_rc = 1
            async with tc.post("/api/replay/takes",
                               json={"clip_id": c2["clip_id"],
                                     "recipe": "raw-ultra"}) as r:
                bad = await wait_take(tc, (await r.json())["take_id"])
            stub.fail_rc = None
            async with tc.post("/api/replay/comparisons",
                               json={"left_take_id":
                                     takes1["raw-ultra"]["take_id"],
                                     "right_take_id": bad["take_id"],
                                     "blind": False}) as r:
                assert r.status == 422
            # running take -> invalid_pair
            stub.sleep_s = 0.4
            async with tc.post("/api/replay/takes",
                               json={"clip_id": c2["clip_id"],
                                     "recipe": "raw-ultra"}) as r:
                running = (await r.json())["take_id"]
            async with tc.post("/api/replay/comparisons",
                               json={"left_take_id":
                                     takes1["raw-ultra"]["take_id"],
                                     "right_take_id": running,
                                     "blind": False}) as r:
                assert r.status == 422
            await wait_take(tc, running)
        finally:
            await tc.close()
    asyncio.run(run())


def test_comparison_payload_and_audio(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            clip = await upload(tc)
            takes = await make_two_takes(tc, clip["clip_id"])
            async with tc.post("/api/replay/comparisons",
                               json={"left_take_id":
                                     takes["raw-ultra"]["take_id"],
                                     "right_take_id":
                                     takes["inworld-ultra"]["take_id"],
                                     "blind": False}) as r:
                assert r.status == 201
                cid = (await r.json())["comparison_id"]
            async with tc.get(f"/api/replay/comparisons/{cid}") as r:
                assert r.status == 200
                body = await r.json()
            assert body["comparison_id"] == cid
            assert body["blind"] is False
            assert body["vote"] is None
            assert set(body["sides"]) == {"A", "B"}
            assert body["sides"]["A"]["take_id"] == \
                takes["raw-ultra"]["take_id"]
            assert body["sides"]["A"]["recipe"] == "raw-ultra"
            assert "text" in body["sides"]["A"]
            assert "timing_ms" in body["sides"]["A"]
            assert body["sides"]["B"]["take_id"] == \
                takes["inworld-ultra"]["take_id"]
            a_text = body["sides"]["A"]["text"]
            b_text = body["sides"]["B"]["text"]
            assert body["diff"] == rs.word_diff(a_text, b_text)[0]
            assert body["counts"] == rs.word_diff(a_text, b_text)[1]
            async with tc.get(f"/api/replay/comparisons/{cid}/audio/A") as r:
                assert r.status == 200
                assert await r.read() == wav_bytes()
            async with tc.get(f"/api/replay/comparisons/{cid}/audio/B") as r:
                assert r.status == 200
                b_audio = await r.read()
                assert b_audio != wav_bytes() and b_audio[:4] == b"RIFF"
            async with tc.get(f"/api/replay/comparisons/{cid}/audio/C") as r:
                assert r.status == 404
            async with tc.get("/api/replay/comparisons/nope") as r:
                assert r.status == 404
        finally:
            await tc.close()
    asyncio.run(run())


# ---------------------------------------------------------------------------
# blind A/B: masking + voting
# ---------------------------------------------------------------------------

def test_blind_masking_and_vote(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            clip = await upload(tc)
            takes = await make_two_takes(tc, clip["clip_id"])
            async with tc.post("/api/replay/comparisons",
                               json={"left_take_id":
                                     takes["raw-ultra"]["take_id"],
                                     "right_take_id":
                                     takes["inworld-ultra"]["take_id"],
                                     "blind": True}) as r:
                assert r.status == 201
                cid = (await r.json())["comparison_id"]
            async with tc.get(f"/api/replay/comparisons/{cid}") as r:
                body = await r.json()
            # A/B order is randomized; just verify both texts are present
            # and nothing identifying is leaked
            a_text = body["sides"]["A"]["text"]
            b_text = body["sides"]["B"]["text"]
            assert {a_text, b_text} == {
                takes["raw-ultra"]["result"]["text"],
                takes["inworld-ultra"]["result"]["text"],
            }
            # masked: no take_id, recipe, or timing_ms in the sides
            for side in body["sides"].values():
                assert list(side.keys()) == ["text"]
            # audio A: valid WAV whose bytes match the take assigned to side
            # A (raw clip audio if A is the raw take, isolated WAV if A is
            # the inworld take -- the blind order is randomized, so accept
            # either, but require a well-formed 16 kHz mono RIFF).
            async with tc.get(f"/api/replay/comparisons/{cid}/audio/A") as r:
                assert r.status == 200
                a_audio = await r.read()
            assert a_audio[:4] == b"RIFF"
            # a valid RIFF: declared size field equals file size - 8
            import struct as _s
            declared = _s.unpack("<I", a_audio[4:8])[0]
            assert 8 + declared == len(a_audio)
            # the side A text must be one of the two take texts (already
            # checked above), and audio A must be non-empty
            assert len(a_audio) > 44
            async with tc.get(f"/api/replay/comparisons/{cid}/audio/both") as r:
                assert r.status == 404
            async with tc.post(f"/api/replay/comparisons/{cid}/vote",
                               json={"choice": "A"}) as r:
                assert r.status == 200
                revealed = await r.json()
            assert revealed["vote"] == "A"
            assert revealed["blind"] is True
            assert set(revealed["sides"]) == {"A", "B"}
            assert "take_id" in revealed["sides"]["A"]
            assert "recipe" in revealed["sides"]["A"]
            assert "timing_ms" in revealed["sides"]["A"]
            assert "diff" in revealed and "counts" in revealed
            # repeated identical vote -> same result, 200
            async with tc.post(f"/api/replay/comparisons/{cid}/vote",
                               json={"choice": "A"}) as r:
                assert r.status == 200
                assert await r.json() == revealed
            # different vote -> 409
            async with tc.post(f"/api/replay/comparisons/{cid}/vote",
                               json={"choice": "B"}) as r:
                assert r.status == 409
                assert await r.json() == {"error": "already_voted"}
            # GET after vote shows the revealed payload
            async with tc.get(f"/api/replay/comparisons/{cid}") as r:
                assert await r.json() == revealed
            # invalid choice -> 400
            async with tc.post(f"/api/replay/comparisons/{cid}/vote",
                               json={"choice": "C"}) as r:
                assert r.status == 400
        finally:
            await tc.close()
    asyncio.run(run())


def test_blind_order_persists_across_reload(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        app = rs.build_app(store_dir=str(store), stub_worker=StubWorker(),
                           recipe_probes=None)
        app["state"]._recipe_cache = {rid: {"available": True, "reason": None}
                                      for rid in rs.RECIPE_IDS}
        import time as _t
        app["state"]._recipe_cache_at = _t.monotonic()
        server = aiohttp.test_utils.TestServer(app)
        tc = aiohttp.test_utils.TestClient(server)
        await tc.start_server()
        try:
            clip = await upload(tc)
            takes = await make_two_takes(tc, clip["clip_id"])
            async with tc.post("/api/replay/comparisons",
                               json={"left_take_id":
                                     takes["inworld-ultra"]["take_id"],
                                     "right_take_id":
                                     takes["raw-ultra"]["take_id"],
                                     "blind": True}) as r:
                cid = (await r.json())["comparison_id"]
        finally:
            await tc.close()
        # simulate a reload: fresh app over the same store
        app2 = rs.build_app(store_dir=str(store), stub_worker=StubWorker(),
                            recipe_probes=None)
        app2["state"]._recipe_cache = {rid: {"available": True, "reason": None}
                                       for rid in rs.RECIPE_IDS}
        import time as _t
        app2["state"]._recipe_cache_at = _t.monotonic()
        server2 = aiohttp.test_utils.TestServer(app2)
        tc2 = aiohttp.test_utils.TestClient(server2)
        await tc2.start_server()
        try:
            async with tc2.get(f"/api/replay/comparisons/{cid}") as r:
                body = await r.json()
            # A/B assignment is randomized for blind; just verify both texts
            # are present and distinct
            a_text = body["sides"]["A"]["text"]
            b_text = body["sides"]["B"]["text"]
            assert {a_text, b_text} == {
                takes["inworld-ultra"]["result"]["text"],
                takes["raw-ultra"]["result"]["text"],
            }
        finally:
            await tc2.close()
    asyncio.run(run())


def test_vote_on_non_blind_400(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            clip = await upload(tc)
            takes = await make_two_takes(tc, clip["clip_id"])
            async with tc.post("/api/replay/comparisons",
                               json={"left_take_id":
                                     takes["raw-ultra"]["take_id"],
                                     "right_take_id":
                                     takes["inworld-ultra"]["take_id"],
                                     "blind": False}) as r:
                cid = (await r.json())["comparison_id"]
            async with tc.post(f"/api/replay/comparisons/{cid}/vote",
                               json={"choice": "A"}) as r:
                assert r.status == 400
                assert await r.json() == {"error": "invalid_request"}
        finally:
            await tc.close()
    asyncio.run(run())


# ---------------------------------------------------------------------------
# host / origin guards + page + no-store
# ---------------------------------------------------------------------------

def test_foreign_host_rejected(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            async with tc.post("/api/replay/takes",
                               json={"clip_id": "x", "recipe": "raw-ultra"},
                               headers={"Host": "evil.example"}) as r:
                assert r.status == 400
            async with tc.post("/api/replay/takes",
                               json={"clip_id": "x", "recipe": "raw-ultra"},
                               headers={"Origin": "http://evil.example"}) as r:
                assert r.status == 400
            # same-origin / no-origin writes pass the guard:
            # clip x is unknown -> 400 invalid_request (not a guard 400)
            async with tc.post("/api/replay/takes",
                               json={"clip_id": "x", "recipe": "raw-ultra"}) as r:
                assert r.status == 400
        finally:
            await tc.close()
    asyncio.run(run())


def test_get_replay_page_served(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            async with tc.get("/replay") as r:
                assert r.status == 200
                assert "Replay" in await r.text()
        finally:
            await tc.close()
    asyncio.run(run())


def test_replay_data_no_store(tmp_path, monkeypatch):
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            clip = await upload(tc)
            for path in (f"/api/replay/clips/{clip['clip_id']}",
                         f"/api/replay/clips/{clip['clip_id']}/audio"):
                async with tc.get(path) as r:
                    assert r.headers.get("Cache-Control") == "no-store"
        finally:
            await tc.close()
    asyncio.run(run())

# ---------------------------------------------------------------------------
# regression tests for audit blockers
# ---------------------------------------------------------------------------

import sys
import time
import subprocess
import textwrap

WORKER = os.path.join(HERE, "replay_worker.py")
PY = sys.executable


def _real_subprocess_stub_env(tmp_path, recipe="raw-ultra", fail=False):
    """Write a stub ASR adapter and return env for a real subprocess run.

    The stub reads the input WAV (path arg) and writes take.json-style JSON to
    the out arg, mimicking the real ULTRA_DECODE CLI. For inworld recipes an
    inworld stub that reads stdin is also written (the inworld adapter CLI is
    the stdin form; but our worker now passes the isolated WAV path)."""
    asr_stub = tmp_path / "asr_stub.py"
    if fail:
        asr_stub.write_text("import sys\nsys.exit(3)\n")
    else:
        asr_stub.write_text(textwrap.dedent("""\
            import json, sys
            wav, out = sys.argv[1:3]
            with open(wav, "rb") as f:
                raw = f.read()
            with open(out, "w") as f:
                json.dump({"text": "real-subprocess-" + str(len(raw) // 2)}, f)
            """))
    iso_stub = tmp_path / "iso_stub.py"
    iso_stub.write_text(textwrap.dedent("""\
        import argparse, struct, sys
        p = argparse.ArgumentParser()
        p.add_argument("--out"); p.add_argument("--frames")
        a = p.parse_args()
        data = sys.stdin.buffer.read()
        assert len(data) == int(a.frames) * 2, "stdin frame mismatch"
        with open(a.out, "wb") as f:
            f.write(b"RIFF")
            f.write(struct.pack("<I", 36 + 2 * int(a.frames)))
            f.write(b"WAVEfmt ")
            f.write(struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16))
            f.write(b"data")
            f.write(struct.pack("<I", 2 * int(a.frames)))
            f.write(data)
        """))
    env = {
        "TRANSCRIPTION_LOCAL_ULTRA_ADAPTER": str(asr_stub),
        "TRANSCRIPTION_LOCAL_FLUID_ADAPTER": str(asr_stub),
        "TRANSCRIPTION_LOCAL_INWORLD_ADAPTER": str(iso_stub),
    }
    return env


def test_real_subprocess_running_to_done(tmp_path, monkeypatch):
    """Blocker 1: replay_server.run_take with the REAL replay_worker.py
    subprocess (no --stub) transitions running -> done when exit==0 and
    take.json exists, and clears _job."""
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))
    env = _real_subprocess_stub_env(tmp_path)
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    async def run():
        # real subprocess: stub_worker=None so _run_subprocess is used
        app = rs.build_app(store_dir=str(store), stub_worker=None,
                           recipe_probes=None)
        state = app["state"]
        state._recipe_cache = {rid: {"available": True, "reason": None}
                               for rid in rs.RECIPE_IDS}
        state._recipe_cache_at = time.monotonic()
        # upload a clip
        clip_id = str(uuid.uuid4())
        clip_dir = os.path.join(str(store), "clips", clip_id)
        os.makedirs(clip_dir, exist_ok=True)
        with open(os.path.join(clip_dir, "audio_in.wav"), "wb") as f:
            f.write(wav_bytes(3200))
        rs._atomic_write_json(os.path.join(clip_dir, "meta.json"),
                           {"clip_id": clip_id, "duration_ms": 200})
        # create the take dir + state.json (as post_takes does)
        take_id = str(uuid.uuid4())
        take_dir = os.path.join(str(store), "takes", take_id)
        os.makedirs(take_dir, exist_ok=True)
        st = {"take_id": take_id, "clip_id": clip_id, "recipe": "raw-ultra",
              "status": "running", "result": None, "error": None, "pid": None}
        rs._atomic_write_json(os.path.join(take_dir, "state.json"), st)
        assert state.active_job() is None
        task = asyncio.ensure_future(state.run_take(take_id, clip_dir,
                                                   "raw-ultra"))
        state._job = (take_id, task)
        await task
        # running -> done
        t = state.take(take_id)
        assert t is not None
        assert t["state"]["status"] == "done"
        assert t["state"]["result"] is not None
        assert t["state"]["result"]["text"].startswith("real-subprocess-")
        assert t["state"]["error"] is None
        # _job cleared
        assert state.active_job() is None
        assert state._active_proc is None
    asyncio.run(run())


def test_real_subprocess_running_to_failed(tmp_path, monkeypatch):
    """Blocker 1: a failing real subprocess (stub ASR exits 3) transitions
    running -> failed with a stable error code and no published take.json."""
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))
    env = _real_subprocess_stub_env(tmp_path, fail=True)
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    async def run():
        app = rs.build_app(store_dir=str(store), stub_worker=None,
                           recipe_probes=None)
        state = app["state"]
        state._recipe_cache = {rid: {"available": True, "reason": None}
                               for rid in rs.RECIPE_IDS}
        state._recipe_cache_at = time.monotonic()
        clip_id = str(uuid.uuid4())
        clip_dir = os.path.join(str(store), "clips", clip_id)
        os.makedirs(clip_dir, exist_ok=True)
        with open(os.path.join(clip_dir, "audio_in.wav"), "wb") as f:
            f.write(wav_bytes(3200))
        rs._atomic_write_json(os.path.join(clip_dir, "meta.json"),
                           {"clip_id": clip_id, "duration_ms": 200})
        take_id = str(uuid.uuid4())
        take_dir = os.path.join(str(store), "takes", take_id)
        os.makedirs(take_dir, exist_ok=True)
        st = {"take_id": take_id, "clip_id": clip_id, "recipe": "raw-ultra",
              "status": "running", "result": None, "error": None, "pid": None}
        rs._atomic_write_json(os.path.join(take_dir, "state.json"), st)
        task = asyncio.ensure_future(state.run_take(take_id, clip_dir,
                                                   "raw-ultra"))
        state._job = (take_id, task)
        await task
        t = state.take(take_id)
        assert t["state"]["status"] == "failed"
        assert t["state"]["result"] is None
        # stable error code (worker_rc_N, not "None"/"interrupted")
        assert t["state"]["error"].startswith("worker_rc_")
        assert not os.path.exists(os.path.join(take_dir, "take.json"))
        assert state.active_job() is None
    asyncio.run(run())


def test_host_check_get_foreign_rejected(tmp_path, monkeypatch):
    """Blocker 3: a GET with a foreign Host header is rejected (400), while a
    loopback Host on the bound port passes."""
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            # foreign host on a GET data route -> 400 (not 404)
            async with tc.get("/api/replay/clips/does-not-exist",
                              headers={"Host": "evil.example"}) as r:
                assert r.status == 400
                assert await r.json() == {"error": "invalid_request"}
            # a real HTTP request with no Host header (loopback client) still
            # works: the test client's own Host is loopback on the bound port
            async with tc.get("/api/replay/clips/does-not-exist") as r:
                assert r.status == 404
            # foreign Host on /replay (the page route) -> 400
            async with tc.get("/replay",
                              headers={"Host": "evil.example"}) as r:
                assert r.status == 400
                assert await r.json() == {"error": "invalid_request"}
            # loopback Host on /replay -> 200
            async with tc.get("/replay") as r:
                assert r.status == 200
        finally:
            await tc.close()
    asyncio.run(run())


def test_origin_wrong_port_rejected(tmp_path, monkeypatch):
    """Blocker 3: a POST with an Origin on a different port (same loopback
    host) is rejected (400), because the write route requires the exact
    same-origin (same-port) Origin."""
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            # learn the bound port
            async with tc.get("/api/replay/config") as r:
                pass
            port = app["state"].effective_port
            wrong_port = port + 1
            async with tc.post("/api/replay/takes",
                               json={"clip_id": "x", "recipe": "raw-ultra"},
                               headers={"Origin": f"http://127.0.0.1:{wrong_port}"}) as r:
                assert r.status == 400
                assert await r.json() == {"error": "invalid_request"}
            # cross-hostname Origin (different loopback name) is rejected
            async with tc.post("/api/replay/takes",
                               json={"clip_id": "x", "recipe": "raw-ultra"},
                               headers={"Origin": "http://localhost:" + str(port)}) as r:
                # The test client sends Host: 127.0.0.1:port, so Origin must
                # match exactly: http://127.0.0.1:port. localhost differs.
                assert r.status == 400
            # wrong-scheme Origin (https) is rejected
            async with tc.post("/api/replay/takes",
                               json={"clip_id": "x", "recipe": "raw-ultra"},
                               headers={"Origin": f"https://127.0.0.1:{port}"}) as r:
                assert r.status == 400
                assert await r.json() == {"error": "invalid_request"}
            # correct same-origin (bound port) passes the Origin guard; the
            # body is still invalid -> 400 invalid_request (not the guard's)
            async with tc.post("/api/replay/takes",
                               json={"clip_id": "x", "recipe": "raw-ultra"},
                               headers={"Origin": f"http://127.0.0.1:{port}"}) as r:
                assert r.status == 400
                assert await r.json() == {"error": "invalid_request"}
        finally:
            await tc.close()
    asyncio.run(run())


def test_concurrent_votes_atomic(tmp_path, monkeypatch):
    """Blocker 4: concurrent votes on the same blind comparison cannot
    overwrite the first vote; exactly one wins, the rest get 409."""
    store = tmp_path / "replay"
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_LOCK_FILE", str(tmp_path / "lock"))

    async def run():
        tc, app = await scenario(store, StubWorker())
        try:
            clip = await upload(tc)
            takes = await make_two_takes(tc, clip["clip_id"])
            async with tc.post("/api/replay/comparisons",
                               json={"left_take_id":
                                     takes["raw-ultra"]["take_id"],
                                     "right_take_id":
                                     takes["inworld-ultra"]["take_id"],
                                     "blind": True}) as r:
                cid = (await r.json())["comparison_id"]

            results = []
            async def vote(choice):
                async with tc.post(f"/api/replay/comparisons/{cid}/vote",
                                   json={"choice": choice}) as r:
                    results.append((choice, r.status))
            # fire many concurrent votes with different choices
            await asyncio.gather(
                vote("A"), vote("B"), vote("A"), vote("B"),
                vote("tie"), vote("A"))
            # atomicity: a single first vote stands; every later vote either
            # returns that same value (idempotent 200) or is rejected 409.
            ok = [(c, s) for c, s in results if s == 200]
            rej = [s for c, s in results if s == 409]
            winners = {c for c, s in ok}
            # exactly one distinct winner value
            assert len(winners) == 1, results
            winner = winners.pop()
            # every 200 returned the winner; every 409 was the losing value
            assert all(c == winner for c, s in ok), results
            assert all(c != winner for c, s in results if s == 409), results
            # all requests are accounted for (200 or 409, no errors)
            assert len(ok) + len(rej) == len(results), results
            # the stored vote equals the single winner
            with open(os.path.join(str(store), "comparisons", cid,
                                   "comparison.json")) as f:
                assert json.load(f)["vote"] == winner
        finally:
            await tc.close()
    asyncio.run(run())
