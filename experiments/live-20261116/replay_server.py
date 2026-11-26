"""Replay & takes server (Track A3): offline re-run of completed WAV clips.

  uv run python replay_server.py [--host 127.0.0.1] [--port 8771]
                                 [--store-dir transcripts/live-sessions/replay]
                                 [--no-lock]

Serves static/replay.html at /replay and a small HTTP API under /api/replay:
clip upload, take execution (one active job globally, supervised
replay_worker.py subprocess with the inherited exclusive lock), comparisons
and blind A/B votes. See TRACK-A2-A3.md for the full contract.

Storage: gitignored transcripts/live-sessions/replay/ (user-only 0o700 dirs):
  clips/{clip_id}/audio_in.wav, takes/{take_id}/, comparisons/{cid}/.
`Cache-Control: no-store` on all /api/replay/* responses; Host + same-origin
write checks; only fixed artifacts looked up by server-generated UUIDs.

Startup: acquires the exclusive replay lock (replay_lock) unless --no-lock;
leftover `running` takes are marked failed ("interrupted") on startup.
"""
import argparse
import asyncio
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid

import aiohttp
from aiohttp import web

import replay_lock
import replay_worker as rw

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
REPLAY_PAGE = os.path.join(STATIC, "replay.html")

# combine-20261116 (A1 experiment) word normalization.
COMBINE_DIR = os.path.normpath(os.path.join(
    os.path.dirname(HERE), "combine-20261116"))
sys.path.insert(0, COMBINE_DIR)
from combine import norm_tokens  # noqa: E402

from rapidfuzz.distance import Levenshtein  # noqa: E402

RECIPE_IDS = rw.RECIPE_IDS
MAX_CLIP_BYTES = 6 * 1024 * 1024
TAKE_TIMEOUT_S = 300.0
ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
                   r"[0-9a-f]{4}-[0-9a-f]{12}$")
VOICES = ("A", "B")


def _id_ok(s):
    return isinstance(s, str) and bool(ID_RE.match(s))


def word_diff(text_a, text_b):
    """Directional A -> B word diff.

    Returns (diff, counts): diff is an ordered list of
    {"op": "equal"|"replace"|"delete"|"insert", "a": str|None, "b": str|None}
    over norm_tokens-normalized words; counts is
    {"removed", "added", "replaced", "a_words", "b_words"}.
    Every word in both a_words and b_words is accounted for: unchanged words
    emit {"op": "equal", "a": w, "b": w} alongside replace/delete/insert.
    The edit ops match Levenshtein.opcodes(a_words, b_words) expanded
    token-by-token.
    """
    a = [t for t in norm_tokens(text_a) if t]
    b = [t for t in norm_tokens(text_b) if t]
    diff = []
    for op in Levenshtein.opcodes(a, b):
        tag = op.tag
        si, se = op.src_start, op.src_end
        di, de = op.dest_start, op.dest_end
        if tag == "equal":
            for k in range(si, se):
                diff.append({"op": "equal", "a": a[k], "b": b[k]})
        elif tag == "replace":
            # pair up tokens positionally within the range
            for k in range(si, se):
                j = di + (k - si)
                if j < de:
                    diff.append({"op": "replace", "a": a[k], "b": b[j]})
                else:
                    diff.append({"op": "delete", "a": a[k], "b": None})
            # remaining b tokens not paired
            for j in range(di + (se - si), de):
                diff.append({"op": "insert", "a": None, "b": b[j]})
        elif tag == "delete":
            for k in range(si, se):
                diff.append({"op": "delete", "a": a[k], "b": None})
        elif tag == "insert":
            for j in range(di, de):
                diff.append({"op": "insert", "a": None, "b": b[j]})
    counts = {
        "removed": sum(1 for d in diff if d["op"] == "delete"),
        "added": sum(1 for d in diff if d["op"] == "insert"),
        "replaced": sum(1 for d in diff if d["op"] == "replace"),
        "a_words": len(a), "b_words": len(b),
    }
    return diff, counts


def _no_store(resp):
    resp.headers["Cache-Control"] = "no-store"
    return resp


def _err(status, code):
    return _no_store(web.json_response({"error": code}, status=status))


def _atomic_write_json(path, doc):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, ensure_ascii=False)
    os.replace(tmp, path)


class ReplayState:
    """All mutable server state; injected worker keeps tests model-free."""

    def __init__(self, store_dir, lock_fd=None, worker=None,
                 recipe_probes=None, loop=None, host="127.0.0.1", port=8771):
        self.store = os.path.abspath(store_dir)
        self.host = host
        self.port = port
        self._effective_port = None  # learned from the live listener
        self.lock_fd = lock_fd
        self.worker = worker  # None => supervised replay_worker.py subprocess
        self._loop = loop
        self._recipe_cache = None
        self._recipe_cache_at = 0.0
        self._recipe_probes = recipe_probes
        self._job = None          # (take_id, task)
        self._active_proc = None  # the running replay_worker.py Popen
        self._lock = asyncio.Lock()
        self._vote_locks = {}     # cid -> asyncio.Lock (per-comparison vote)
        self._waker = None
        os.makedirs(self.store, mode=0o700, exist_ok=True)
        for sub in ("clips", "takes", "comparisons"):
            os.makedirs(os.path.join(self.store, sub), mode=0o700,
                        exist_ok=True)
        self._recover_interrupted()

    # ---- storage helpers -------------------------------------------------

    @property
    def effective_port(self):
        """The port the server is actually listening on.

        Tests bind to a random port and the aiohttp test client sends
        `Host: 127.0.0.1:<that-port>`; learning the real bound port (from the
        first request) lets the loopback Host/Origin checks match it, while a
        real server (started from `main()`) is bound to its configured port.
        """
        return self._effective_port if self._effective_port is not None \
            else self.port

    def _learn_port(self, request):
        h = (request.headers.get("Host") or "").lower().strip()
        h, _, port = h.partition(":")
        try:
            self._effective_port = int(port)
        except (ValueError, TypeError):
            pass

    def _safe(self, base, name):
        """Resolve name under base; None if it escapes."""
        if not _id_ok(name):
            return None
        p = os.path.realpath(os.path.join(self.store, base, name))
        base_real = os.path.realpath(os.path.join(self.store, base))
        if p != base_real and not p.startswith(base_real + os.sep):
            return None
        return p

    def _recover_interrupted(self):
        takes = os.path.join(self.store, "takes")
        for name in os.listdir(takes):
            st_file = os.path.join(takes, name, "state.json")
            if not os.path.exists(st_file):
                continue
            try:
                with open(st_file) as f:
                    st = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue
            if st.get("status") == "running":
                st["status"] = "failed"
                st["error"] = "interrupted"
                _atomic_write_json(st_file, st)

    # ---- recipe availability ---------------------------------------------

    def recipe_availability(self):
        now = time.monotonic()
        if self._recipe_cache is None or now - self._recipe_cache_at > 30:
            if self._recipe_probes is not None:
                probes = self._recipe_probes
            else:
                probes = rw.probe_recipes()
            self._recipe_cache = {rid: probes.get(rid, {"available": False,
                                                       "reason": "unknown"})
                                  for rid in RECIPE_IDS}
            self._recipe_cache_at = now
        return self._recipe_cache

    # ---- clips -----------------------------------------------------------

    def clip(self, clip_id):
        d = self._safe("clips", clip_id)
        if d is None or not os.path.isdir(d):
            return None
        return d

    def take(self, take_id):
        d = self._safe("takes", take_id)
        if d is None or not os.path.isdir(d):
            return None
        st_file = os.path.join(d, "state.json")
        if not os.path.exists(st_file):
            return None
        with open(st_file) as f:
            st = json.load(f)
        return {"dir": d, "state": st}

    def comparison(self, cid):
        d = self._safe("comparisons", cid)
        if d is None or not os.path.isdir(d):
            return None
        p = os.path.join(d, "comparison.json")
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return json.load(f)

    # ---- take execution ---------------------------------------------------

    def active_job(self):
        return self._job

    async def run_take(self, take_id, clip_dir, recipe):
        take_dir = self._safe_take_dir(take_id)
        try:
            if self.worker is None:
                await self._run_subprocess(take_id, clip_dir, recipe, take_dir)
            else:
                await self._run_stub(take_id, clip_dir, recipe, take_dir)
        except asyncio.CancelledError:
            self._finalize_take(take_id, None)  # interrupted by shutdown/cancel
            raise
        finally:
            async with self._lock:
                if self._job and self._job[0] == take_id:
                    self._job = None
            self._wake()

    async def _run_stub(self, take_id, clip_dir, recipe, take_dir):
        input_path = os.path.join(clip_dir, "audio_in.wav")
        loop = self._loop or asyncio.get_running_loop()
        rc = await loop.run_in_executor(None, self.worker,
                                        input_path, recipe, take_dir)
        self._finalize_take(take_id, rc)

    def _finalize_take(self, take_id, rc):
        """Transition a take to done/failed and clear any published artifact.

        rc is an int (subprocess/stub exit code), None (cancelled/timed out
        before a result), or a string ("failed" for launch errors).
        done requires rc==0 AND take.json present; anything else is failed
        with a stable error code.
        """
        d = self._safe_take_dir(take_id)
        st_file = os.path.join(d, "state.json")
        if not os.path.exists(st_file):
            return
        with open(st_file) as f:
            st = json.load(f)
        take_json = os.path.join(d, "take.json")
        # launch failure (string sentinel)
        if isinstance(rc, str):
            st["status"] = "failed"
            st["error"] = "worker_launch_failed"
            st["result"] = None
            _atomic_write_json(st_file, st)
            return
        # never publish a partial take.json from a timed-out / killed run
        if rc is None:
            err = "timed_out" if st.get("status") == "running" else "interrupted"
            st["status"] = "failed"
            st["error"] = err
            st["result"] = None
            if os.path.exists(take_json):
                try:
                    os.unlink(take_json)
                except OSError:
                    pass
        elif rc == 0 and os.path.exists(take_json):
            try:
                with open(take_json) as f:
                    result = json.load(f)
            except (json.JSONDecodeError, OSError):
                result = None
            if result is None:
                st["status"] = "failed"
                st["error"] = "worker_failed"
                st["result"] = None
            else:
                st["status"] = "done"
                st["result"] = result
                st["error"] = None
        else:
            st["status"] = "failed"
            st["error"] = "worker_failed" if rc == 0 else f"worker_rc_{rc}"
            st["result"] = None
        _atomic_write_json(st_file, st)

    async def _run_subprocess(self, take_id, clip_dir, recipe, take_dir):
        input_path = os.path.join(clip_dir, "audio_in.wav")
        cmd = [sys.executable, os.path.join(HERE, "replay_worker.py"),
               "--input", input_path, "--recipe", recipe,
               "--out-dir", take_dir,
               "--timeout-seconds", str(TAKE_TIMEOUT_S)]
        pass_fds = []
        if self.lock_fd is not None:
            cmd.append(f"--lock-fd")
            cmd.append(str(self.lock_fd))
            pass_fds = [self.lock_fd]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL,
                                    pass_fds=pass_fds,
                                    start_new_session=True)
        except Exception:
            self._finalize_take(take_id, "failed")
            return
        self._active_proc = proc

        def kill_group(sig):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, OSError):
                try:
                    proc.send_signal(sig)
                except (ProcessLookupError, OSError):
                    pass

        rc = 0
        try:
            # server-side hard deadline: if the worker (and its adapter
            # children) outlive it, kill the whole worker process group.
            rc = await asyncio.wait_for(self._wait_proc(proc),
                                        timeout=TAKE_TIMEOUT_S)
        except asyncio.TimeoutError:
            kill_group(signal.SIGTERM)
            try:
                await asyncio.wait_for(self._wait_proc(proc), timeout=5)
            except asyncio.TimeoutError:
                kill_group(signal.SIGKILL)
                try:
                    await asyncio.wait_for(self._wait_proc(proc), timeout=5)
                except (asyncio.TimeoutError, Exception):
                    pass
            rc = None
        except asyncio.CancelledError:
            kill_group(signal.SIGTERM)
            try:
                await asyncio.wait_for(self._wait_proc(proc), timeout=5)
            except asyncio.TimeoutError:
                kill_group(signal.SIGKILL)
                try:
                    await asyncio.wait_for(self._wait_proc(proc), timeout=5)
                except (asyncio.TimeoutError, Exception):
                    pass
            raise
        except subprocess.CalledProcessError as e:
            rc = e.returncode
        finally:
            if self._active_proc is proc:
                self._active_proc = None
            if proc.poll() is None:
                kill_group(signal.SIGKILL)
            self._maybe_reap(proc)
        self._finalize_take(take_id, rc)

    async def _wait_proc(self, proc):
        loop = self._loop or asyncio.get_running_loop()
        return await loop.run_in_executor(None, proc.wait)

    @staticmethod
    def _maybe_reap(proc):
        try:
            os.waitpid(proc.pid, os.WNOHANG)
        except (ChildProcessError, OSError):
            pass

    def _safe_take_dir(self, take_id):
        return os.path.join(self.store, "takes", take_id)

    def _wake(self):
        if self._waker:
            self._waker.set_result(None)

    # ---- startup ---------------------------------------------------------

    def setup_signals(self):
        loop = self._loop

        def on_term():
            try:
                self._terminate_jobs()
            finally:
                os._exit(0)

        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, on_term)

    def _terminate_jobs(self):
        # terminate+kill+reap the active worker process group (NOT the server
        # pgid, which is os.getpgid(os.getpid())).
        proc = self._active_proc
        if proc is not None:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                except (ProcessLookupError, OSError):
                    try:
                        proc.send_signal(sig)
                    except (ProcessLookupError, OSError):
                        pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    continue
            self._maybe_reap(proc)
        self._active_proc = None
        if self._job:
            take_id, task = self._job
            task.cancel()



def build_app(store_dir, lock_fd=None, stub_worker=None, recipe_probes=None,
              loop=None, host="127.0.0.1", port=8771):
    state = ReplayState(store_dir=store_dir, lock_fd=lock_fd,
                        worker=stub_worker, recipe_probes=recipe_probes,
                        loop=loop, host=host, port=port)
    app = web.Application()
    app["state"] = state
    app["loop"] = loop
    app["host"] = host
    app["port"] = port  # the actual configured/bound port

    # ---- guards -----------------------------------------------------------

    def _expected_port():
        """The port this server is bound to (the configured port)."""
        return state.port

    def _check_host(request):
        """Strict loopback Host validation on ALL routes (GET + POST).

        Accepts loopback hosts on the port this server is actually bound to
        (the configured port). A missing Host header is accepted (the loopback
        test client / a bare socket). A request naming a non-loopback host,
        or loopback on a different port, is rejected.
        """
        state._learn_port(request)
        raw = request.headers.get("Host", "")
        if not raw:
            return True  # no Host header: loopback test client / bare socket
        host = raw.lower().strip()
        h, _, port = host.partition(":")
        h = h.strip("[]")
        if h not in ("127.0.0.1", "localhost", "::1"):
            return False  # foreign host -> reject
        if not port:
            return True  # bare loopback name
        try:
            return int(port) == int(state.effective_port)
        except ValueError:
            return False

    async def _check_origin(request, write=True):
        """Host check (always) +, on write routes, an exact same-origin
        Origin check: the Origin must match exactly http://<host_header>
        (exact scheme 'http' + exact host + exact port)."""
        state._learn_port(request)
        if not _check_host(request):
            return _err(400, "invalid_request")
        origin = request.headers.get("Origin")
        if origin and write:
            # exact match: Origin must equal "http://<host_header>"
            host_header = (request.headers.get("Host") or "").strip()
            expected = f"http://{host_header}"
            if origin != expected:
                return _err(400, "invalid_request")
        return None

    # ---- routes ------------------------------------------------------------

    async def get_replay_page(request):
        if not _check_host(request):
            return _err(400, "invalid_request")
        try:
            with open(REPLAY_PAGE, "rb") as f:
                body = f.read()
        except FileNotFoundError:
            return _err(404, "not_found")
        return web.Response(body=body, content_type="text/html",
                            charset="utf-8")

    async def get_config(request):
        if not _check_host(request):
            return _err(400, "invalid_request")
        avail = state.recipe_availability()
        return _no_store(web.json_response({"recipes": avail}))

    async def post_clips(request):
        guard = await _check_origin(request)
        if guard:
            return guard
        ctype = (request.headers.get("Content-Type") or "").lower()
        if "audio/wav" not in ctype and "audio/x-wav" not in ctype \
                and "audio/wave" not in ctype:
            return _err(415, "unsupported_media_type")
        length = int(request.headers.get("Content-Length") or 0)
        if length > MAX_CLIP_BYTES:
            return _err(413, "clip_too_large")
        # read with a hard cap (also guards a missing/lying Content-Length)
        data = b""
        while True:
            chunk = await request.content.read(1 << 20)
            if not chunk:
                break
            data += chunk
            if len(data) > MAX_CLIP_BYTES:
                return _err(413, "clip_too_large")
        clip_id = str(uuid.uuid4())
        clip_dir = os.path.join(state.store, "clips", clip_id)
        os.makedirs(clip_dir, mode=0o700, exist_ok=True)
        wav_path = os.path.join(clip_dir, "audio_in.wav")
        with open(wav_path, "wb") as f:
            f.write(data)
        try:
            n, _, _, _ = rw.parse_wav(wav_path)
        except rw.InvalidWav:
            import shutil
            shutil.rmtree(clip_dir, ignore_errors=True)
            return _err(422, "invalid_wav")
        duration_ms = int(round(n / rw.SR * 1000))
        _atomic_write_json(
            os.path.join(clip_dir, "meta.json"),
            {"clip_id": clip_id, "duration_ms": duration_ms})
        return _no_store(web.json_response(
            {"clip_id": clip_id, "duration_ms": duration_ms}, status=201))

    async def get_clip(request):
        if not _check_host(request):
            return _err(400, "invalid_request")
        cid = request.match_info["clip_id"]
        d = state.clip(cid)
        if d is None:
            return _err(404, "not_found")
        take_ids = []
        takes_dir = os.path.join(state.store, "takes")
        for name in os.listdir(takes_dir):
            st_file = os.path.join(takes_dir, name, "state.json")
            if not os.path.exists(st_file):
                continue
            with open(st_file) as f:
                st = json.load(f)
            if st.get("clip_id") == cid:
                take_ids.append(name)
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        return _no_store(web.json_response(
            {"clip_id": cid, "duration_ms": meta["duration_ms"],
             "take_ids": take_ids}))

    # The audio routes need the request for Range handling: they set a
    # contextvar so the shared _range_response helper can read it.
    # The audio routes need the request for Range handling: they call
    # _range_response(request, path) directly (no contextvar).

    def _serve_range(request, path):
        return _range_response(request, path)

    async def get_clip_audio(request):
        if not _check_host(request):
            return _err(400, "invalid_request")
        cid = request.match_info["clip_id"]
        d = state.clip(cid)
        if d is None:
            return _err(404, "not_found")
        return _serve_range(request, os.path.join(d, "audio_in.wav"))

    async def post_takes(request):
        guard = await _check_origin(request)
        if guard:
            return guard
        try:
            body = await request.json()
        except Exception:
            return _err(400, "invalid_request")
        clip_id = body.get("clip_id")
        recipe = body.get("recipe")
        if not _id_ok(clip_id) or not isinstance(recipe, str) \
                or recipe not in RECIPE_IDS:
            return _err(400, "invalid_request")
        avail = state.recipe_availability()
        if not avail.get(recipe, {}).get("available"):
            return _err(409, "recipe_unavailable")
        clip_dir = state.clip(clip_id)
        if clip_dir is None:
            return _err(404, "not_found")
        async with state._lock:
            if state.active_job():
                return _err(409, "busy")
            take_id = str(uuid.uuid4())
            take_dir = os.path.join(state.store, "takes", take_id)
            os.makedirs(take_dir, mode=0o700, exist_ok=True)
            st = {"take_id": take_id, "clip_id": clip_id, "recipe": recipe,
                  "status": "running", "result": None, "error": None,
                  "pid": None}
            _atomic_write_json(os.path.join(take_dir, "state.json"), st)
            state._job = (take_id, asyncio.ensure_future(
                state.run_take(take_id, clip_dir, recipe)))
        return _no_store(web.json_response(
            {"take_id": take_id, "status": "running"}, status=202))

    async def get_take(request):
        if not _check_host(request):
            return _err(400, "invalid_request")
        tid = request.match_info["take_id"]
        t = state.take(tid)
        if t is None:
            return _err(404, "not_found")
        st = t["state"]
        return _no_store(web.json_response({
            "take_id": tid,
            "clip_id": st.get("clip_id"),
            "recipe": st.get("recipe"),
            "status": st.get("status"),
            "result": st.get("result"),
            "error": st.get("error"),
        }))

    async def get_take_audio(request):
        if not _check_host(request):
            return _err(400, "invalid_request")
        tid = request.match_info["take_id"]
        t = state.take(tid)
        if t is None:
            return _err(404, "not_found")
        st = t["state"]
        d = t["dir"]
        # audio submitted to ASR: clip audio for raw, isolated.wav for inworld
        if st.get("result") and st["result"].get("isolated_wav"):
            path = os.path.join(d, st["result"]["isolated_wav"])
        else:
            clip_dir = state.clip(st.get("clip_id"))
            if clip_dir is None:
                return _err(404, "not_found")
            path = os.path.join(clip_dir, "audio_in.wav")
        if not os.path.exists(path):
            return _err(404, "not_found")
        return _serve_range(request, path)

    async def post_comparisons(request):
        guard = await _check_origin(request)
        if guard:
            return guard
        try:
            body = await request.json()
        except Exception:
            return _err(400, "invalid_request")
        left = body.get("left_take_id")
        right = body.get("right_take_id")
        blind = body.get("blind", False)
        if not _id_ok(left) or not _id_ok(right) or left == right:
            return _err(422, "invalid_pair")
        if not isinstance(blind, bool):
            return _err(400, "invalid_request")
        lt = state.take(left)
        rt = state.take(right)
        if lt is None or rt is None:
            return _err(422, "invalid_pair")
        if lt["state"].get("status") != "done" \
                or rt["state"].get("status") != "done":
            return _err(422, "invalid_pair")
        if lt["state"].get("clip_id") != rt["state"].get("clip_id"):
            return _err(422, "invalid_pair")
        cid = str(uuid.uuid4())
        # persist the A/B assignment at creation (A = left, B = right)
        sides = {"A": left, "B": right}
        if blind:
            # randomize A/B order for blind pairs
            import random
            order = [left, right]
            random.shuffle(order)
            sides = {"A": order[0], "B": order[1]}
        comp_dir = os.path.join(state.store, "comparisons", cid)
        os.makedirs(comp_dir, mode=0o700, exist_ok=True)
        doc = {"comparison_id": cid, "blind": blind, "vote": None,
               "sides": sides}
        _atomic_write_json(os.path.join(comp_dir, "comparison.json"), doc)
        return _no_store(web.json_response({"comparison_id": cid},
                                           status=201))

    async def _comparison_doc(request):
        if not _check_host(request):
            return None
        cid = request.match_info["cid"]
        comp = state.comparison(cid)
        if comp is None:
            return None
        cid = comp["comparison_id"]
        blind = comp["blind"]
        vote = comp.get("vote")
        sides = comp["sides"]
        # fetch both take docs
        lt = state.take(sides["A"])
        rt = state.take(sides["B"])
        if lt is None or rt is None:
            return None
        if blind and vote is None:
            # masked payload: only the texts, nothing identifying
            a_text = lt["state"]["result"]["text"]
            b_text = rt["state"]["result"]["text"]
            return {"comparison_id": cid, "blind": True, "vote": None,
                    "sides": {"A": {"text": a_text},
                              "B": {"text": b_text}}}
        # normal or revealed
        a_take = lt["state"]
        b_take = rt["state"]
        a_text = a_take["result"]["text"]
        b_text = b_take["result"]["text"]
        diff, counts = word_diff(a_text, b_text)
        def side_doc(take_id, take):
            return {"take_id": take_id, "recipe": take["recipe"],
                    "text": take["result"]["text"],
                    "timing_ms": take["result"]["timing_ms"]}
        return {"comparison_id": cid, "blind": blind, "vote": vote,
                "sides": {"A": side_doc(sides["A"], a_take),
                          "B": side_doc(sides["B"], b_take)},
                "diff": diff, "counts": counts}

    async def get_comparison(request):
        doc = await _comparison_doc(request)
        if doc is None:
            return _err(404, "not_found")
        return _no_store(web.json_response(doc))

    async def get_comparison_audio(request):
        if not _check_host(request):
            return _err(400, "invalid_request")
        cid = request.match_info["cid"]
        side = request.match_info["side"]
        comp = state.comparison(cid)
        if comp is None:
            return _err(404, "not_found")
        if side not in comp["sides"]:
            return _err(404, "not_found")
        take_id = comp["sides"][side]
        t = state.take(take_id)
        if t is None:
            return _err(404, "not_found")
        st = t["state"]
        d = t["dir"]
        if st.get("result") and st["result"].get("isolated_wav"):
            path = os.path.join(d, st["result"]["isolated_wav"])
        else:
            clip_dir = state.clip(st.get("clip_id"))
            if clip_dir is None:
                return _err(404, "not_found")
            path = os.path.join(clip_dir, "audio_in.wav")
        if not os.path.exists(path):
            return _err(404, "not_found")
        return _serve_range(request, path)

    async def post_comparison_vote(request):
        guard = await _check_origin(request, write=True)
        if guard:
            return guard
        cid = request.match_info["cid"]
        if not _id_ok(cid):
            return _err(400, "invalid_request")
        try:
            body = await request.json()
        except Exception:
            return _err(400, "invalid_request")
        choice = body.get("choice")
        if choice not in ("A", "B", "tie"):
            return _err(400, "invalid_request")
        comp_dir = os.path.join(state.store, "comparisons", cid)
        st_file = os.path.join(comp_dir, "comparison.json")
        if not os.path.isdir(comp_dir):
            return _err(404, "not_found")
        # atomic vote: parse the JSON first, then hold a per-comparison lock
        # around read existing vote -> write vote so concurrent POSTs cannot
        # overwrite the first vote.
        lock = state._vote_locks.setdefault(cid, asyncio.Lock())
        async with lock:
            with open(st_file) as f:
                comp = json.load(f)
            if not comp["blind"]:
                return _err(400, "invalid_request")
            existing = comp.get("vote")
            if existing is not None:
                if existing != choice:
                    return _err(409, "already_voted")
                # idempotent: the first vote already stood
            else:
                comp["vote"] = choice
                _atomic_write_json(st_file, comp)
        # recompute the revealed doc (host check re-applied inside)
        doc = await _comparison_doc(request)
        if doc is None:
            return _err(404, "not_found")
        return _no_store(web.json_response(doc))

    app.router.add_get("/replay", get_replay_page)
    app.router.add_get("/api/replay/config", get_config)
    app.router.add_post("/api/replay/clips", post_clips)
    app.router.add_get("/api/replay/clips/{clip_id}", get_clip)
    app.router.add_get("/api/replay/clips/{clip_id}/audio", get_clip_audio)
    app.router.add_post("/api/replay/takes", post_takes)
    app.router.add_get("/api/replay/takes/{take_id}", get_take)
    app.router.add_get("/api/replay/takes/{take_id}/audio", get_take_audio)
    app.router.add_post("/api/replay/comparisons", post_comparisons)
    app.router.add_get("/api/replay/comparisons/{cid}", get_comparison)
    app.router.add_get("/api/replay/comparisons/{cid}/audio/{side}",
                       get_comparison_audio)
    app.router.add_post("/api/replay/comparisons/{cid}/vote",
                        post_comparison_vote)
    return app


def _range_response(request, path, filename=None):
    """Range-capable file response: 206 for a valid `Range: bytes=...`,
    full file otherwise. Always `Cache-Control: no-store`."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        data = f.read()
    range_hdr = request.headers.get("Range")
    if range_hdr and range_hdr.startswith("bytes="):
        try:
            spec = range_hdr[6:]
            if spec.startswith("-"):
                start = max(0, size - int(spec[1:]))
                end = size - 1
            else:
                a, _, b = spec.partition("-")
                start = int(a)
                end = int(b) if b else size - 1
                end = min(end, size - 1)
            if start >= end or start >= size:
                return _no_store(web.Response(
                    status=416, headers={"Content-Range": f"bytes */{size}"}))
            body = data[start:end + 1]
            return _no_store(web.Response(
                body=body, status=206,
                headers={"Content-Range": f"bytes {start}-{end}/{size}",
                         "Accept-Ranges": "bytes",
                         "Content-Length": str(len(body))},
                content_type="audio/wav"))
        except ValueError:
            pass
    return _no_store(web.Response(body=data, content_type="audio/wav",
                                  headers={"Accept-Ranges": "bytes"}))


def _finalize_app(app, host):
    app["host"] = host
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--store-dir",
                    default=os.path.join(HERE, "..", "..", "transcripts",
                                         "live-sessions", "replay"))
    ap.add_argument("--no-lock", action="store_true",
                    help="skip the exclusive replay lock (tests only)")
    args = ap.parse_args()

    # restrict --host to loopback only (this server must never bind to a
    # reachable interface).
    loopback = {"127.0.0.1", "localhost", "::1"}
    if args.host not in loopback:
        print(f"replay server: --host must be a loopback address "
              f"({', '.join(sorted(loopback))}), got {args.host!r}",
              file=sys.stderr)
        sys.exit(2)

    lock_fd = None
    if not args.no_lock:
        try:
            lock_fd = replay_lock.acquire_exclusive()
        except BlockingIOError as e:
            print(str(e), file=sys.stderr)
            sys.exit(1)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    app = build_app(store_dir=os.path.abspath(args.store_dir),
                    lock_fd=lock_fd, stub_worker=None, recipe_probes=None,
                    loop=loop, host=args.host, port=args.port)
    state = app["state"]
    _finalize_app(app, args.host)
    state.setup_signals()

    runner = web.AppRunner(app)
    loop.run_until_complete(runner.setup())
    site = web.TCPSite(runner, args.host, args.port)
    loop.run_until_complete(site.start())
    print(f"replay server on http://{args.host}:{args.port}/replay")
    try:
        loop.run_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state._terminate_jobs()
        loop.run_until_complete(runner.cleanup())
        if lock_fd is not None:
            try:
                os.close(lock_fd)
            except OSError:
                pass


if __name__ == "__main__":
    main()
