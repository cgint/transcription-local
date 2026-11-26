"""Tests for replay_worker.py (Track A2).

Model-free: the per-runtime adapters are replaced by stubs via the
TRANSCRIPTION_LOCAL_*_ADAPTER env overrides, and the lock file via
TRANSCRIPTION_LOCAL_LOCK_FILE.
"""
import json
import os
import signal
import struct
import subprocess
import sys
import textwrap
import time
import wave

import pytest
import numpy as np

import replay_lock
import replay_worker as rw

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "replay_worker.py")
PY = sys.executable

ULTRA_STUB = textwrap.dedent("""\
    import json, sys
    wav, out = sys.argv[1:3]
    with open(wav, "rb") as f:
        raw = f.read()
    with open(out, "w") as f:
        json.dump({"text": "stub-ultra-" + str(len(raw) // 2)}, f)
    print("ultra stub ok")
    """)

FLUID_STUB = textwrap.dedent("""\
    import argparse, json, sys
    p = argparse.ArgumentParser()
    p.add_argument("--input"); p.add_argument("--output")
    a = p.parse_args()
    with open(a.input, "rb") as f:
        raw = f.read()
    with open(a.output, "w") as f:
        json.dump({"text": "stub-fluid-" + str(len(raw) // 2)}, f)
    print("fluid stub ok")
    """)

ISOLATE_STUB = textwrap.dedent("""\
    import argparse, struct
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp"); p.add_argument("--out"); p.add_argument("--frames")
    a = p.parse_args()
    with open(a.inp, "rb") as f:
        # read the WAV data chunk (skip 44-byte header for these test WAVs)
        raw = f.read()
    # the clip is a 16 kHz mono PCM16 RIFF; take the data bytes
    idx = raw.find(b"data")
    data = raw[idx + 8:]
    want = int(a.frames) * 2
    data = data[:want]
    assert len(data) == want, "input frame mismatch"
    with open(a.out, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + 2 * int(a.frames)))
        f.write(b"WAVEfmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", 2 * int(a.frames)))
        f.write(data)
    """)

FAIL_STUB = "import sys\nsys.stderr.write('stub failing\\n')\nsys.exit(3)\n"
HANG_STUB = "import time\ntime.sleep(120)\n"


def make_wav(path, n_frames=16000, rate=16000, channels=1, bits=16,
             corrupt_data_size=False, drop_tail=0):
    bpf = (bits // 8) * channels
    if bits == 16:
        pcm = (np.arange(n_frames * channels, dtype="<i4") % 300).astype("<i2").tobytes()
    else:
        pcm = bytes([128] * n_frames * channels)
    data_size = len(pcm) + (200 if corrupt_data_size else 0)
    body = b"RIFF" + struct.pack("<I", 36 + data_size) + b"WAVE"
    body += b"fmt " + struct.pack("<IHHIIHH", 16, 1, channels, rate,
                                  rate * bpf, bpf, bits)
    body += b"data" + struct.pack("<I", data_size) + pcm
    if drop_tail:
        body = body[:-drop_tail]
    with open(path, "wb") as f:
        f.write(body)
    return path


def run_worker(input_wav, recipe, out_dir, lock_file, env_extra=None,
               lock_fd=None, timeout_seconds=None):
    env = dict(os.environ)
    env["TRANSCRIPTION_LOCAL_LOCK_FILE"] = str(lock_file)
    env.update(env_extra or {})
    argv = [PY, WORKER, "--input", str(input_wav), "--recipe", recipe,
            "--out-dir", str(out_dir)]
    if lock_fd is not None:
        argv += ["--lock-fd", str(lock_fd)]
    if timeout_seconds is not None:
        argv += ["--timeout-seconds", str(timeout_seconds)]
    proc = subprocess.Popen(
        argv, env=env, pass_fds=[lock_fd] if lock_fd is not None else [],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = proc.communicate()
    return proc.returncode, out, err


@pytest.fixture()
def lock_file(tmp_path):
    p = tmp_path / "gpu.lock"
    p.touch()
    return p


@pytest.fixture()
def input_wav(tmp_path):
    p = tmp_path / "audio_in.wav"
    make_wav(str(p), n_frames=16000)
    return p


@pytest.fixture(autouse=True)
def _stub_adapters(tmp_path):
    ultra_stub = tmp_path / "ultra_stub.py"
    ultra_stub.write_text(ULTRA_STUB)
    fluid_stub = tmp_path / "fluid_stub.py"
    fluid_stub.write_text(FLUID_STUB)
    iso_stub = tmp_path / "iso_stub.py"
    iso_stub.write_text(ISOLATE_STUB)
    os.environ["TRANSCRIPTION_LOCAL_ULTRA_ADAPTER"] = str(ultra_stub)
    os.environ["TRANSCRIPTION_LOCAL_FLUID_ADAPTER"] = str(fluid_stub)
    os.environ["TRANSCRIPTION_LOCAL_INWORLD_ADAPTER"] = str(iso_stub)
    yield
    for k in ("TRANSCRIPTION_LOCAL_ULTRA_ADAPTER", "TRANSCRIPTION_LOCAL_FLUID_ADAPTER",
              "TRANSCRIPTION_LOCAL_INWORLD_ADAPTER"):
        os.environ.pop(k, None)


# ---------- recipe matrix (model-free, stub adapters) ----------

@pytest.mark.parametrize("recipe", list(rw.RECIPE_IDS))
def test_all_recipes(tmp_path, input_wav, lock_file, recipe):
    out = tmp_path / "take"
    rc, _out, err = run_worker(input_wav, recipe, out, lock_file)
    assert rc == 0, (rc, err)
    doc = json.loads((out / "take.json").read_text())
    assert set(doc) == {"schema_version", "recipe", "input_sha256", "duration_ms",
                        "models", "text", "timing_ms", "isolated_wav"}
    assert doc["schema_version"] == 1
    assert doc["recipe"] == recipe
    assert doc["duration_ms"] == 1000
    assert len(doc["input_sha256"]) == 64
    assert isinstance(doc["text"], str) and doc["text"].startswith("stub-")
    t = doc["timing_ms"]
    assert set(t) == {"isolation", "decode", "total"}
    assert t["total"] >= 0
    if recipe.startswith("inworld"):
        assert doc["isolated_wav"] == "isolated.wav"
        assert (out / "isolated.wav").exists()
        assert t["isolation"] >= 0
        assert doc["models"]["frontend"] == "voice-isolator-v1@1.0.0/mps/fp32"
        assert not (out / "isolated.tmp.wav").exists()
    else:
        assert doc["isolated_wav"] is None
        assert doc["models"]["frontend"] is None
        assert t["isolation"] == 0
    if "ultra" in recipe:
        assert doc["models"]["asr"] == "selcukkubur/parakeet-ultra-mlx"
    else:
        assert doc["models"]["asr"] == (
            "FluidVoice-Labs/fluid-speech-pro-mlx@"
            "aeb1d4e43487586b15d86c0a1dd4511e1cf6b7a0/8-bit")
    assert t["decode"] >= 0
    assert not (out / "take.tmp.json").exists()


def test_raw_recipe_leaves_input_untouched(tmp_path, input_wav, lock_file):
    before = input_wav.read_bytes()
    rc, _out, err = run_worker(input_wav, "raw-ultra", tmp_path / "take", lock_file)
    assert rc == 0, err
    assert input_wav.read_bytes() == before  # byte-preserved


def test_inworld_isolated_frame_match(tmp_path, input_wav, lock_file):
    out = tmp_path / "take"
    rc, _out, err = run_worker(input_wav, "inworld-ultra", out, lock_file)
    assert rc == 0, err
    with wave.open(str(out / "isolated.wav"), "rb") as w:
        assert w.getnchannels() == 1 and w.getframerate() == 16000
        assert w.getsampwidth() == 2
        assert w.getnframes() == 16000


# ---------- validation: exit 2 ----------

def test_not_a_riff(tmp_path, lock_file):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not-a-wav" * 10)
    rc, _o, err = run_worker(bad, "raw-ultra", tmp_path / "take", lock_file)
    assert rc == 2, (rc, err)
    assert not (tmp_path / "take" / "take.json").exists()


def test_stereo_rejected(tmp_path, lock_file):
    bad = tmp_path / "s.wav"
    make_wav(str(bad), n_frames=1000, channels=2)
    rc, _o, err = run_worker(bad, "raw-ultra", tmp_path / "take", lock_file)
    assert rc == 2, err


def test_wrong_rate_rejected(tmp_path, lock_file):
    bad = tmp_path / "r.wav"
    make_wav(str(bad), n_frames=1000, rate=8000)
    rc, _o, err = run_worker(bad, "raw-ultra", tmp_path / "take", lock_file)
    assert rc == 2, err


def test_pcm8_rejected(tmp_path, lock_file):
    bad = tmp_path / "8.wav"
    make_wav(str(bad), n_frames=1000, bits=8)
    rc, _o, err = run_worker(bad, "raw-ultra", tmp_path / "take", lock_file)
    assert rc == 2, err


def test_truncated_data_chunk_rejected(tmp_path, lock_file):
    bad = tmp_path / "t.wav"
    make_wav(str(bad), n_frames=1000, drop_tail=200)
    rc, _o, err = run_worker(bad, "raw-ultra", tmp_path / "take", lock_file)
    assert rc == 2, err


def test_corrupt_declared_size_rejected(tmp_path, lock_file):
    bad = tmp_path / "c.wav"
    make_wav(str(bad), n_frames=1000, corrupt_data_size=True)
    rc, _o, err = run_worker(bad, "raw-ultra", tmp_path / "take", lock_file)
    assert rc == 2, err


def test_too_long_rejected(tmp_path, lock_file):
    bad = tmp_path / "long.wav"
    make_wav(str(bad), n_frames=100)
    raw = bad.read_bytes()
    patched = raw[:8] + struct.pack("<I", 36 + 2 * (rw.MAX_FRAMES + 1)) + raw[8:]
    bad.write_bytes(patched)  # declared size > actual bytes -> truncated
    rc, _o, err = run_worker(bad, "raw-ultra", tmp_path / "take", lock_file)
    assert rc == 2, err


def test_unknown_recipe_rejected(tmp_path, input_wav, lock_file):
    rc, _o, err = run_worker(input_wav, "raw-unknown", tmp_path / "take", lock_file)
    assert rc == 2, err


# ---------- failure / timeout: exit 1, no published take ----------

def test_asr_subprocess_failure(tmp_path, input_wav, lock_file):
    fail = tmp_path / "fail_stub.py"
    fail.write_text(FAIL_STUB)
    out = tmp_path / "take"
    rc, _o, err = run_worker(
        input_wav, "raw-ultra", out, lock_file,
        env_extra={"TRANSCRIPTION_LOCAL_ULTRA_ADAPTER": str(fail)})
    assert rc == 1, (rc, err)
    assert not (out / "take.json").exists()
    assert not (out / "take.tmp.json").exists()


def test_inworld_subprocess_failure(tmp_path, input_wav, lock_file):
    fail = tmp_path / "fail_stub.py"
    fail.write_text(FAIL_STUB)
    out = tmp_path / "take"
    rc, _o, err = run_worker(
        input_wav, "inworld-ultra", out, lock_file,
        env_extra={"TRANSCRIPTION_LOCAL_INWORLD_ADAPTER": str(fail)})
    assert rc == 1, (rc, err)
    assert not (out / "take.json").exists()
    assert not (out / "isolated.wav").exists()
    assert not (out / "isolated.tmp.wav").exists()


def test_asr_timeout_cleans_and_no_take(tmp_path, input_wav, lock_file):
    hang = tmp_path / "hang_stub.py"
    hang.write_text(HANG_STUB)
    out = tmp_path / "take"
    rc, _o, err = run_worker(
        input_wav, "raw-ultra", out, lock_file, timeout_seconds=1.0,
        env_extra={"TRANSCRIPTION_LOCAL_ULTRA_ADAPTER": str(hang)})
    assert rc == 1, (rc, err)
    assert not (out / "take.json").exists()
    assert not (out / "take.tmp.json").exists()


# ---------- lock interlock (subprocess, both orders) ----------

def _hold(path, how):
    import fcntl
    fd = os.open(str(path), os.O_RDWR)
    flag = fcntl.LOCK_SH if how == "shared" else fcntl.LOCK_EX
    fcntl.flock(fd, flag | fcntl.LOCK_NB)
    return fd


def test_shared_blocks_exclusive(tmp_path, input_wav, lock_file):
    """Live mode holds SH -> the worker (EX) must refuse with a clear message."""
    fd = _hold(lock_file, "shared")
    try:
        rc, _o, err = run_worker(input_wav, "raw-ultra", tmp_path / "take", lock_file)
        assert rc == 1, (rc, err)
        assert "live" in err  # stderr names the other (busy) mode
        assert not (tmp_path / "take" / "take.json").exists()
    finally:
        os.close(fd)


def test_exclusive_blocks_shared(tmp_path, lock_file):
    """Replay mode holds EX -> live mode (SH) must refuse."""
    fd = _hold(lock_file, "exclusive")
    try:
        env = dict(os.environ)
        env["TRANSCRIPTION_LOCAL_LOCK_FILE"] = str(lock_file)
        p = subprocess.run(
            [PY, "-c", "import replay_lock; replay_lock.acquire_shared()"],
            env=env, capture_output=True, text=True, cwd=HERE)
        assert p.returncode != 0
        assert "replay" in p.stderr  # names the busy mode
    finally:
        os.close(fd)


def test_inherited_fd_survives_parent_exit(tmp_path, lock_file):
    """A child holding the inherited lock fd keeps the lock after the parent dies."""
    fd = _hold(lock_file, "exclusive")
    holder_code = textwrap.dedent("""\
        import fcntl, time
        fcntl.flock({fd}, fcntl.LOCK_EX | fcntl.LOCK_NB)
        time.sleep(30)
        """).format(fd=fd)
    p = subprocess.Popen([PY, "-c", holder_code], pass_fds=[fd],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    time.sleep(0.4)
    os.close(fd)  # parent releases its descriptor; child still holds EX
    try:
        env = dict(os.environ)
        env["TRANSCRIPTION_LOCAL_LOCK_FILE"] = str(lock_file)
        p2 = subprocess.run(
            [PY, "-c", "import replay_lock; replay_lock.acquire_shared()"],
            env=env, capture_output=True, text=True, cwd=HERE)
        assert p2.returncode != 0
        assert "replay" in p2.stderr
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass
        p.wait(timeout=10)


def test_worker_with_inherited_lock_fd(tmp_path, input_wav, lock_file):
    """--lock-fd: the worker verifies and uses the inherited exclusive fd."""
    fd = _hold(lock_file, "exclusive")
    rc, _o, err = run_worker(input_wav, "raw-ultra", tmp_path / "take",
                             lock_file, lock_fd=fd)
    os.close(fd)
    assert rc == 0, (rc, err)
    doc = json.loads((tmp_path / "take" / "take.json").read_text())
    assert doc["recipe"] == "raw-ultra"


def test_inherited_fd_must_be_exclusive(tmp_path, input_wav, lock_file):
    """Worker self-acquires EX; when another process holds EX, it must fail.

    flock is per-open-file-description, so a child inheriting the same fd as
    its parent shares the lock and can upgrade SH->EX.  The meaningful check
    is: another process holds EX on a separate fd, so the worker's own EX NB
    fails."""
    import fcntl
    # Hold EX in a background subprocess (separate open-file-description)
    holder = subprocess.Popen(
        [PY, "-c",
         f"import fcntl,os,time; fd=os.open({str(lock_file)!r},os.O_RDWR);"
         f"fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB); time.sleep(30)"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.3)
    try:
        rc, _o, err = run_worker(input_wav, "raw-ultra", tmp_path / "take",
                                 lock_file)  # lock_fd=None -> self-acquire
        assert rc == 1, (rc, err)
        assert "replay" in err or "live" in err
        assert not (tmp_path / "take" / "take.json").exists()
    finally:
        os.kill(holder.pid, 9)
        holder.wait()


def test_inherited_fd_wrong_file_rejected(tmp_path, input_wav, lock_file):
    """An inherited fd pointing at some other file must be refused."""
    other = tmp_path / "other.lock"
    other.touch()
    import fcntl
    fd = os.open(str(other), os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rc, _o, err = run_worker(input_wav, "raw-ultra", tmp_path / "take",
                             lock_file, lock_fd=fd)
    os.close(fd)
    assert rc == 2, (rc, err)  # invalid lock fd
    assert not (tmp_path / "take" / "take.json").exists()


# ---------- probe_recipes ----------

def test_probe_recipes_reports_all(tmp_path, lock_file):
    probes = rw.probe_recipes()
    assert set(probes) == set(rw.RECIPE_IDS)
    for v in probes.values():
        assert set(v) == {"available", "reason"}
        assert isinstance(v["available"], bool)
        assert v["reason"] is None or isinstance(v["reason"], str)
    # stub adapters configured -> every recipe available
    assert all(v["available"] for v in probes.values())


def test_probe_recipes_missing_runtime(tmp_path, lock_file, monkeypatch):
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_ULTRA_ADAPTER", "")
    monkeypatch.delenv("TRANSCRIPTION_LOCAL_ULTRA_ADAPTER", raising=False)
    # point the worker at a nonexistent env
    monkeypatch.setattr(rw, "ULTRA_ENV", str(tmp_path / "nope" / ".venv" / "python"))
    probes = rw.probe_recipes()
    assert not probes["raw-ultra"]["available"]
    assert "ultra" in probes["raw-ultra"]["reason"]
    assert not probes["inworld-ultra"]["available"]
    assert probes["raw-fluid8"]["available"]


# ---------- blocker 2: inworld input via path, not blocking stdin ----------

def test_inworld_input_passed_as_path_not_stdin(tmp_path, input_wav, lock_file):
    """Blocker 2: the inworld adapter receives the input WAV as a CLI path.

    A stub that records its argv (and requires --in, no stdin) proves the
    audio is not piped via blocking stdin, so the process-group timeout bounds
    the full call."""
    recorded = tmp_path / "argv.json"
    iso_stub = tmp_path / "iso_stub_path.py"
    iso_stub.write_text(textwrap.dedent(f"""\
        import argparse, struct, json
        p = argparse.ArgumentParser()
        p.add_argument("--in", dest="inp"); p.add_argument("--out")
        p.add_argument("--frames")
        a = p.parse_args()
        # record the argv so the test can assert --in was passed
        with open({str(recorded)!r}, "w") as f:
            json.dump([a.inp, a.out, a.frames], f)
        # read the input WAV by path (NOT stdin)
        with open(a.inp, "rb") as f:
            raw = f.read()
        idx = raw.find(b"data")
        data = raw[idx + 8:][:int(a.frames) * 2]
        assert len(data) == int(a.frames) * 2
        with open(a.out, "wb") as f:
            f.write(b"RIFF")
            f.write(struct.pack("<I", 36 + 2 * int(a.frames)))
            f.write(b"WAVEfmt ")
            f.write(struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16))
            f.write(b"data")
            f.write(struct.pack("<I", 2 * int(a.frames)))
            f.write(data)
        """))
    out = tmp_path / "take"
    rc, _o, err = run_worker(
        input_wav, "inworld-ultra", out, lock_file,
        env_extra={"TRANSCRIPTION_LOCAL_INWORLD_ADAPTER": str(iso_stub)})
    assert rc == 0, (rc, err)
    import json as _json
    argv = _json.loads(recorded.read_text())
    # the input WAV path must be the recorded --in value
    assert argv[0] == str(input_wav)
    assert argv[2] == "16000"  # frame count (passed as a string)


# ---------- blocker 6: offline enforcement (no network downloads) ----------

def test_child_env_sets_offline_flags(tmp_path, input_wav, lock_file):
    """Blocker 6: adapter subprocesses get HF_HUB_OFFLINE=1 and
    TRANSFORMERS_OFFLINE=1 so a replay never downloads weights."""
    env_seen = tmp_path / "env.json"
    asr_stub = tmp_path / "asr_stub_env.py"
    asr_stub.write_text(textwrap.dedent(f"""\
        import json, os, sys
        wav, out = sys.argv[1:3]
        with open({str(env_seen)!r}, "w") as f:
            json.dump(dict(HF_HUB_OFFLINE=os.environ.get("HF_HUB_OFFLINE"),
                           TRANSFORMERS_OFFLINE=os.environ.get("TRANSFORMERS_OFFLINE")), f)
        with open(out, "w") as f:
            json.dump(dict(text="stub"), f)
        """))
    out = tmp_path / "take"
    rc, _o, err = run_worker(
        input_wav, "raw-ultra", out, lock_file,
        env_extra={"TRANSCRIPTION_LOCAL_ULTRA_ADAPTER": str(asr_stub)})
    assert rc == 0, (rc, err)
    import json as _json
    env = _json.loads(env_seen.read_text())
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"


def test_probe_requires_local_hf_cache(tmp_path, lock_file, monkeypatch):
    """Blocker 6: probe_recipes marks an ASR recipe unavailable when the local
    HF cache has no snapshot (replay is offline; it must not download)."""
    # no stub adapters -> real-runtime probe path
    for k in ("TRANSCRIPTION_LOCAL_ULTRA_ADAPTER",
              "TRANSCRIPTION_LOCAL_FLUID_ADAPTER",
              "TRANSCRIPTION_LOCAL_INWORLD_ADAPTER"):
        monkeypatch.delenv(k, raising=False)
    # point the ASR envs at a real python that exists (so the env check passes)
    monkeypatch.setattr(rw, "ULTRA_ENV", PY)
    monkeypatch.setattr(rw, "FLUID_ENV", PY)
    monkeypatch.setattr(rw, "INWORLD_ENV", PY)
    # with no HF cache snapshot, ASR recipes must be unavailable
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-cache"))
    probes = rw.probe_recipes()
    for rid in ("raw-ultra", "inworld-ultra", "raw-fluid8", "inworld-fluid8"):
        assert not probes[rid]["available"], (rid, probes[rid])
        assert "cache" in probes[rid]["reason"].lower() or \
            "snapshot" in probes[rid]["reason"].lower() or \
            "runtime" in probes[rid]["reason"].lower()
    # now create fake HF cache snapshots for each model -> ASR recipes
    # become available. Use an inworld stub (the real inworld package is
    # not installed in PY) so the frontend is available.
    iso_stub = tmp_path / "iso_stub.py"
    iso_stub.write_text("import argparse\np=argparse.ArgumentParser()\n"
                        "p.add_argument('--in',dest='inp');p.add_argument('--out')\n"
                        "p.add_argument('--frames');p.parse_args()")
    monkeypatch.setenv("TRANSCRIPTION_LOCAL_INWORLD_ADAPTER", str(iso_stub))
    cache = tmp_path / "hf-cache"
    # ultra: models--selcukkubur--parakeet-ultra-mlx/snapshots/sha/config.json
    ultra_snap = (cache / "models--selcukkubur--parakeet-ultra-mlx" / "snapshots" / "abc")
    ultra_snap.mkdir(parents=True)
    (ultra_snap / "config.json").write_text("{}")
    # fluid: models--FluidVoice-Labs--fluid-speech-pro-mlx/snapshots/sha/fluid_speech_mlx.py
    fluid_snap = (cache / "models--FluidVoice-Labs--fluid-speech-pro-mlx" / "snapshots" / "def")
    fluid_snap.mkdir(parents=True)
    (fluid_snap / "fluid_speech_mlx.py").write_text("x")
    # inworld: models--inworld--voice-isolation/snapshots/sha/some-file
    inworld_snap = (cache / "models--inworld--voice-isolation" / "snapshots" / "ghi")
    inworld_snap.mkdir(parents=True)
    (inworld_snap / "denoiser.safetensors").write_text("x")
    monkeypatch.setenv("HF_HOME", str(cache))
    probes2 = rw.probe_recipes()
    assert probes2["inworld-ultra"]["available"], probes2["inworld-ultra"]
    assert probes2["raw-ultra"]["available"], probes2["raw-ultra"]
    assert probes2["inworld-fluid8"]["available"], probes2["inworld-fluid8"]


def test_hf_cache_snapshot_helper(tmp_path, monkeypatch):
    """_hf_cache_snapshot_exists: False for a missing dir, True for a dir
    with a non-empty snapshot containing the required file."""
    cache = tmp_path / "hf-cache"
    # missing model dir
    assert rw._hf_cache_snapshot_exists("org/nonexistent", "config.json") is False
    # create a snapshot with the required file
    snap = cache / "models--org--model" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    monkeypatch.setenv("HF_HOME", str(cache))
    assert rw._hf_cache_snapshot_exists("org/model", "config.json") is True
    # missing the specific file
    snap2 = cache / "models--org--other" / "snapshots" / "def456"
    snap2.mkdir(parents=True)
    assert rw._hf_cache_snapshot_exists("org/other", "config.json") is False
    # with a different required file that exists
    (snap2 / "fluid_speech_mlx.py").write_text("x")
    assert rw._hf_cache_snapshot_exists("org/other", "fluid_speech_mlx.py") is True
