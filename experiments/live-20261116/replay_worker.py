"""Replay worker (Track A2): one completed WAV -> one take.

CLI:
  python replay_worker.py --input /abs/audio_in.wav --recipe inworld-ultra \
      --out-dir /abs/new-take-dir [--lock-fd N] [--timeout-seconds 300]

- input: RIFF WAV, mono, PCM16, 16 kHz, 1..2_880_000 frames (<=180 s);
  anything else exits 2.
- recipes: raw-ultra, inworld-ultra, raw-fluid8, inworld-fluid8.
- adapters run as child processes in the pinned uv environments (or stub
  adapters via the TRANSCRIPTION_LOCAL_*_ADAPTER env overrides, used by tests),
  each in its own process group; the exclusive lock fd is inherited via
  pass_fds.
- publishes take.json atomically (tmp -> os.replace) after all artifacts.
- exit 0 = committed, 2 = invalid args/input, 1 = other failure.
  Diagnostics on stderr are short and carry no transcript content.

Stdlib + numpy only; importable without MLX.
"""
import argparse
import hashlib
import json
import os
import signal
import struct
import subprocess
import sys
import time

import numpy as np

import replay_lock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

SR = 16000
MAX_FRAMES = SR * 180  # 2,880,000

# Pinned runtimes (no network at runtime; probes are local-only).
ULTRA_ENV = os.path.join(ROOT, "experiments", "demo-20261118", ".venv", "bin", "python")
ULTRA_REPO = "selcukkubur/parakeet-ultra-mlx"
ULTRA_DECODE = os.path.join(ROOT, "experiments", "ultra-mlx-20261118", "decode.py")
INWORLD_ENV = os.path.join(ROOT, "experiments", "noise-2x2-20261123", ".venv", "bin", "python")
INWORLD_PKG = "inworld-voice-isolation"
INWORLD_PKG_VERSION = "1.0.0"
INWORLD_CHECKPOINT = "voice-isolator-v1"
FLUID_ENV = os.path.join(ROOT, "experiments", "fluid-mlx-20261122", ".venv", "bin", "python")
FLUID_DECODE = os.path.join(ROOT, "experiments", "fluid-mlx-20261122", "decode.py")
FLUID_SNAPSHOT = "aeb1d4e43487586b15d86c0a1dd4511e1cf6b7a0"

RECIPE_IDS = ("raw-ultra", "inworld-ultra", "raw-fluid8", "inworld-fluid8")

# Tests override the adapters with stubs via these env vars.
ENV_KEY = {
    "ultra": "TRANSCRIPTION_LOCAL_ULTRA_ADAPTER",
    "inworld": "TRANSCRIPTION_LOCAL_INWORLD_ADAPTER",
    "fluid": "TRANSCRIPTION_LOCAL_FLUID_ADAPTER",
}


def _adapter_env(prefix):
    key = {"ultra": "TRANSCRIPTION_LOCAL_ULTRA_ADAPTER",
           "inworld": "TRANSCRIPTION_LOCAL_INWORLD_ADAPTER",
           "fluid": "TRANSCRIPTION_LOCAL_FLUID_ADAPTER"}.get(prefix)
    return os.environ.get(key) if key else None


def _adapter_argv(prefix, args):
    override = _adapter_env(prefix)
    if override:
        cmd = override.split()
        # "-m module" form (real inworld adapter) or "script.py" form (stubs)
        if cmd and cmd[0] == "-m":
            return [sys.executable, *cmd, *args]
        return [sys.executable, cmd[0], *args]
    if prefix == "ultra":
        return [ULTRA_ENV, ULTRA_DECODE, ULTRA_REPO, *args]
    if prefix == "inworld":
        return [INWORLD_ENV, "-m", "replay_worker_adapter_inworld", *args]
    return [FLUID_ENV, FLUID_DECODE, *args]



class InvalidWav(Exception):
    pass


def parse_wav(path):
    """Strict RIFF/WAVE PCM16 mono 16 kHz parser.

    Returns (n_frames, bytes_per_frame, data_offset, data_size).
    Raises InvalidWav on anything not exactly the accepted format or on a
    truncated file (declared size exceeds bytes present).
    """
    with open(path, "rb") as f:
        head = f.read(12)
    if len(head) < 12:
        raise InvalidWav("not a RIFF file (too short)")
    if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        raise InvalidWav("not a RIFF/WAVE file")
    declared = struct.unpack("<I", head[4:8])[0]
    fsize = os.path.getsize(path)
    if fsize < 8 + declared:
        raise InvalidWav("truncated (declared size exceeds file)")
    with open(path, "rb") as f:
        pos = 12
        fmt = None
        data = None
        while pos + 8 <= fsize:
            f.seek(pos)
            hdr = f.read(8)
            if len(hdr) < 8:
                raise InvalidWav("truncated chunk header")
            cid, sz = hdr[:4], struct.unpack("<I", hdr[4:])[0]
            if pos + 8 + sz > fsize:
                raise InvalidWav(f"truncated chunk {cid!r}")
            if cid == b"fmt ":
                fmt = f.read(sz)
            elif cid == b"data":
                data = (pos + 8, sz)
            pos += 8 + sz + (sz & 1)  # chunks are word-aligned
    if fmt is None:
        raise InvalidWav("missing fmt chunk")
    if len(fmt) < 16:
        raise InvalidWav("short fmt chunk")
    audio_fmt, channels, rate, _, _, bits = struct.unpack("<HHIIHH", fmt[:16])
    if audio_fmt != 1:
        raise InvalidWav(f"not PCM (audio format {audio_fmt})")
    if channels != 1:
        raise InvalidWav(f"not mono ({channels} channels)")
    if rate != SR:
        raise InvalidWav(f"not 16 kHz ({rate} Hz)")
    if bits != 16:
        raise InvalidWav(f"not PCM16 ({bits} bits)")
    if data is None:
        raise InvalidWav("missing data chunk")
    n = data[1] // 2
    if not (1 <= n <= MAX_FRAMES):
        raise InvalidWav(f"frame count out of range ({n})")
    return n, 2, data[0], data[1]


def read_audio(path, data_offset, data_size):
    """Return (float32 mono in [-1, 1), raw PCM16 bytes)."""
    with open(path, "rb") as f:
        f.seek(data_offset)
        raw = f.read(data_size)
    n = data_size // 2
    samples = np.frombuffer(raw, dtype="<i2", count=n)
    return (samples / 32768.0).astype(np.float32), raw


def write_pcm16(path, frames):
    """Write a 16 kHz mono PCM16 RIFF WAV.

    `frames` is either a numpy/sequence of int16 samples (length = sample
    count, `2 * len(frames)` bytes written) or a raw bytes/bytearray PCM
    payload (the bytes are written verbatim). The RIFF size always matches the
    bytes actually written.
    """
    if isinstance(frames, (bytes, bytearray)):
        payload = bytes(frames)
    else:
        payload = np.ascontiguousarray(frames).tobytes()
    n_bytes = len(payload)
    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + n_bytes))
        f.write(b"WAVEfmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, SR, SR * 2, 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", n_bytes))
        f.write(payload)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hf_cache_snapshot_exists(repo, required_file=None):
    """True if the local HuggingFace cache has a snapshot for the given repo.

    Replay runs offline (HF_HUB_OFFLINE=1), so the model must already be
    cached locally. Checks `models--<org>--<repo>/snapshots/<sha>/<required_file>`.
    """
    cache = os.environ.get("HF_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface", "hub")
    # repo is "org/name" -> "models--org--name"
    org, _, name = repo.partition("/")
    model_dir = os.path.join(cache, f"models--{org}--{name}")
    snapshots = os.path.join(model_dir, "snapshots")
    if not os.path.isdir(snapshots):
        return False
    try:
        entries = os.listdir(snapshots)
    except OSError:
        return False
    for sha in entries:
        snap_dir = os.path.join(snapshots, sha)
        if not os.path.isdir(snap_dir):
            continue
        if required_file:
            if os.path.exists(os.path.join(snap_dir, required_file)):
                return True
        else:
            # accept any non-empty snapshot dir containing config.json
            if os.path.exists(os.path.join(snap_dir, "config.json")):
                return True
            # or any file at all (some models don't have config.json)
            try:
                files = os.listdir(snap_dir)
                if any(os.path.isfile(os.path.join(snap_dir, f)) for f in files):
                    return True
            except OSError:
                continue
    return False


def _inworld_cached():
    """True if the inworld voice-isolator runtime is locally available.

    Checks: (1) the pinned .venv exists, (2) the HF hub cache has a
    models--inworld--* directory with a non-empty snapshot.
    """
    if not os.path.exists(INWORLD_ENV):
        return False
    cache = os.environ.get("HF_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface", "hub")
    if not os.path.isdir(cache):
        return False
    try:
        entries = os.listdir(cache)
    except OSError:
        return False
    for e in entries:
        if e.startswith("models--inworld--"):
            snapshots = os.path.join(cache, e, "snapshots")
            if not os.path.isdir(snapshots):
                continue
            try:
                for sha in os.listdir(snapshots):
                    snap_dir = os.path.join(snapshots, sha)
                    if os.path.isdir(snap_dir):
                        files = os.listdir(snap_dir)
                        if any(os.path.isfile(os.path.join(snap_dir, f))
                               for f in files):
                            return True
            except OSError:
                continue
    return False


def probe_recipes():
    """Local-only prerequisite probe (no model load, no network) for GET /config.

    Returns {recipe: {"available": bool, "reason": str|None}}.
    Every ASR recipe requires the pinned venv + a local HF cache snapshot
    (replay is offline, must never download weights). Inworld recipes
    additionally require the inworld venv + local HF cache for the isolator."""
    envs = {"ultra": (ULTRA_ENV, None), "inworld": (INWORLD_ENV, INWORLD_PKG),
            "fluid": (FLUID_ENV, None)}
    # Pre-check the HF cache for each ASR model (specific paths)
    ultra_cached = _hf_cache_snapshot_exists(ULTRA_REPO, "config.json")
    fluid_cached = _hf_cache_snapshot_exists(
        "FluidVoice-Labs/fluid-speech-pro-mlx", "fluid_speech_mlx.py")
    inworld_cached = _inworld_cached()
    avail = {}
    for name, (env, pkg) in envs.items():
        if _adapter_env(name):  # stub adapter configured: always available
            avail[name] = True
            continue
        if not os.path.exists(env):
            avail[name] = False
            continue
        if pkg:
            probe = [env, "-c", f"import importlib.metadata as m; m.version('{pkg}')"]
        else:
            probe = [env, "-c", "pass"]
        try:
            r = subprocess.run(probe, capture_output=True, text=True, timeout=60)
            avail[name] = (r.returncode == 0)
        except Exception:
            avail[name] = False
        # ASR runtimes need a local model snapshot (offline replay)
        if name == "ultra":
            avail[name] = bool(avail[name]) and ultra_cached
        elif name == "fluid":
            avail[name] = bool(avail[name]) and fluid_cached
        elif name == "inworld":
            avail[name] = bool(avail[name]) and inworld_cached
    out = {}
    for rid in RECIPE_IDS:
        front, asr = rid.split("-", 1)
        a_front = avail.get(front, False) if front == "inworld" else True
        a_asr = avail.get("ultra" if asr == "ultra" else "fluid", False)
        ok = a_front and a_asr
        reason = None
        if not ok:
            missing = "inworld" if not a_front else ("ultra" if asr == "ultra" else "fluid")
            env_path = envs[missing][0]
            if missing in ("ultra", "fluid"):
                if not os.path.exists(env_path):
                    reason = f"missing {missing} runtime ({env_path})"
                else:
                    reason = f"missing {missing} HF cache snapshot (offline)"
            else:
                if not os.path.exists(env_path):
                    reason = f"missing inworld runtime ({env_path})"
                else:
                    reason = "missing inworld HF cache snapshot (offline)"
        out[rid] = {"available": ok, "reason": reason}
    return out


class Worker:
    def __init__(self, args, lock_fd=None):
        self.args = args
        self.out = args.out_dir
        self.lock_fd = lock_fd  # inherited EX fd (int) or None (self-acquire)
        self._own_fd = None
        self._fd = None

    def acquire_lock(self):
        if self.lock_fd is not None:
            replay_lock.verify_inherited_exclusive(self.lock_fd)
            self._fd = self.lock_fd
            return
        self._own_fd = replay_lock.acquire_exclusive()
        self._fd = self._own_fd

    def release_lock(self):
        # never close a fd we inherited (the parent owns its lifetime)
        if self._own_fd is not None:
            try:
                os.close(self._own_fd)
            except OSError:
                pass

    def run(self):
        t_total0 = time.monotonic()
        args = self.args
        if args.recipe not in RECIPE_IDS:
            raise InvalidWav(f"unknown recipe {args.recipe!r}")
        os.makedirs(self.out, exist_ok=True)
        if os.path.exists(os.path.join(self.out, "take.json")):
            raise InvalidWav(f"output not new: {os.path.join(self.out, 'take.json')}")
        n, _, d_off, d_sz = parse_wav(args.input)
        audio, raw = read_audio(args.input, d_off, d_sz)
        duration_ms = int(round(n / SR * 1000))
        sha = sha256_of(args.input)
        front, asr = args.recipe.split("-", 1)
        isolation_ms = 0
        asr_wav = args.input
        isolated_path = None
        if front == "inworld":
            tmp_isolated = os.path.join(self.out, "isolated.tmp.wav")
            asr_wav = tmp_isolated
            t0 = time.monotonic()
            rc = self._run_inworld(args.input, tmp_isolated, n)
            iso_n, _, _, _ = parse_wav(tmp_isolated)
            if iso_n != n:
                raise RuntimeError(f"inworld frame count mismatch ({iso_n} != {n})")
            os.replace(tmp_isolated, os.path.join(self.out, "isolated.wav"))
            isolated_path = "isolated.wav"
            isolation_ms = int(round((time.monotonic() - t0) * 1000))
            asr_wav = os.path.join(self.out, "isolated.wav")
        tmp_json = os.path.join(self.out, "take.tmp.json")
        t0 = time.monotonic()
        text = self._run_asr(asr, asr_wav, tmp_json)
        decode_ms = int(round((time.monotonic() - t0) * 1000))
        total_ms = int(round((time.monotonic() - t_total0) * 1000))
        models = {"frontend": None, "asr": None}
        if front == "inworld":
            models["frontend"] = f"{INWORLD_CHECKPOINT}@{INWORLD_PKG_VERSION}/mps/fp32"
        if asr == "ultra":
            models["asr"] = ULTRA_REPO
        else:
            models["asr"] = f"FluidVoice-Labs/fluid-speech-pro-mlx@{FLUID_SNAPSHOT}/8-bit"
        doc = {
            "schema_version": 1,
            "recipe": args.recipe,
            "input_sha256": sha,
            "duration_ms": duration_ms,
            "models": models,
            "text": text,
            "timing_ms": {"isolation": isolation_ms, "decode": decode_ms,
                          "total": total_ms},
            "isolated_wav": isolated_path,
        }
        with open(tmp_json, "w") as f:
            json.dump(doc, f, ensure_ascii=False)
        os.replace(tmp_json, os.path.join(self.out, "take.json"))
        return doc

    def _child_env(self):
        env = dict(os.environ)
        for k in ENV_KEY.values():
            if k in os.environ:
                env[k] = os.environ[k]
        env["TRANSCRIPTION_LOCAL_LOCK_FILE"] = replay_lock.lock_file()
        # offline: never download weights over the network on a replay run
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        return env

    def _pass_fds(self):
        return [self._fd] if self._fd is not None else []

    def _signal_tree(self, pid, sig):
        """Signal a child process and any direct/indirect descendants."""
        pids = []
        stack = [pid]
        while stack:
            cur = stack.pop()
            pids.append(cur)
            try:
                out = subprocess.check_output(
                    ["pgrep", "-P", str(cur)], stderr=subprocess.DEVNULL, text=True
                )
                for line in out.splitlines():
                    line = line.strip()
                    if line.isdigit():
                        stack.append(int(line))
            except (subprocess.CalledProcessError, FileNotFoundError, OSError):
                pass
        for p in reversed(pids):
            try:
                os.kill(p, sig)
            except (ProcessLookupError, OSError):
                pass

    def _reap(self, proc, timeout=None):
        """Wait with timeout; terminate/kill process tree and reap."""
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            for sig, grace in ((signal.SIGTERM, 5), (signal.SIGKILL, 10)):
                self._signal_tree(proc.pid, sig)
                try:
                    return proc.wait(timeout=grace)
                except subprocess.TimeoutExpired:
                    continue
            return proc.wait(timeout=grace)

    def _run_inworld(self, input_wav, out_wav, frames):
        """Run the inworld isolator, passing the input WAV path (not stdin).

        The adapter reads the WAV by path so the whole call is bounded by the
        process-group timeout -- no blocking stdin write that outlives it.
        Adapters inherit the worker's process group (no start_new_session),
        so killing the worker's pgid kills all adapters and releases the lock.
        """
        argv = _adapter_argv("inworld", ["--in", input_wav, "--out", out_wav,
                                         "--frames", str(frames)])
        proc = subprocess.Popen(
            argv, pass_fds=self._pass_fds(),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, env=self._child_env())
        rc = self._reap(proc, timeout=self.args.timeout_seconds)
        if rc != 0:
            raise RuntimeError(f"inworld isolate failed (rc={rc})")
        return rc

    def _run_asr(self, asr, asr_wav, out_json):
        prefix = "ultra" if asr == "ultra" else "fluid"
        if asr == "ultra":
            argv = _adapter_argv(prefix, [asr_wav, out_json])
        else:
            argv = _adapter_argv(prefix, ["--input", asr_wav, "--output", out_json])
        proc = subprocess.Popen(
            argv, pass_fds=self._pass_fds(),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, env=self._child_env())
        rc = self._reap(proc, timeout=self.args.timeout_seconds)
        if rc != 0:
            raise RuntimeError(f"asr {asr} failed (rc={rc})")
        with open(out_json, "r") as f:
            return json.load(f)["text"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lock-fd", type=int, default=None)
    ap.add_argument("--timeout-seconds", type=float, default=300.0)
    args = ap.parse_args(argv)
    args.out_dir = os.path.abspath(args.out_dir)
    w = Worker(args, lock_fd=args.lock_fd)
    try:
        w.acquire_lock()
    except BlockingIOError as e:
        print(str(e), file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"lock fd invalid: {e}", file=sys.stderr)
        return 2
    try:
        w.run()
    except InvalidWav as e:
        print(f"invalid input: {e}", file=sys.stderr)
        _cleanup(w)
        return 2
    except Exception:
        print("replay failed", file=sys.stderr)
        _cleanup(w)
        return 1
    finally:
        w.release_lock()
    return 0


def _cleanup(w):
    for f in ("take.tmp.json", "isolated.tmp.wav"):
        p = os.path.join(w.out, f)
        if os.path.exists(p):
            try:
                os.unlink(p)
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main())
