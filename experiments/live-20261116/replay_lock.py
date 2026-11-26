"""Replay/live mutex (Track A2).

One fixed file in the user's cache dir, flocked with fcntl.flock, shared
across ports and worktrees on this host:

- the live server (server.py) holds a SHARED lock for its whole process
  lifetime, taken before any model/executor work starts;
- the replay server and standalone replay workers hold an EXCLUSIVE lock;
- a busy lock in the other mode means stop that mode (clear stderr).

The lock file is never deleted. Locks are released only by closing
descriptors, so a surviving child (inherited via pass_fds) keeps holding
the lock after the parent exits.
"""
import fcntl
import os

CACHE_DIR = os.path.join(os.path.expanduser("~"), "Library", "Caches",
                         "transcription-local")
DEFAULT_LOCK_FILE = os.path.join(CACHE_DIR, "gpu.lock")

BUSY_MSG = (
    "transcription-local lock is busy ({other} mode holds it).\n"
    "Stop the {other} mode on this machine (server: Ctrl+C in its terminal;\n"
    "replay server: same) and try again.")


def lock_file():
    return os.environ.get("TRANSCRIPTION_LOCAL_LOCK_FILE", DEFAULT_LOCK_FILE)


def _open(path):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    return fd


def _blocked(path, fd, mode_name, holder):
    raise BlockingIOError(
        f"EAGAIN: cannot take {mode_name} lock on {path}: "
        f"{BUSY_MSG.format(other=holder)}")


def acquire_shared():
    """Nonblocking SH lock (live server). Returns the held fd.

    Raises BlockingIOError if an exclusive lock (replay) is held."""
    path = lock_file()
    fd = _open(path)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        _blocked(path, fd, "shared", "replay")
    return fd


def acquire_exclusive():
    """Nonblocking EX lock (replay server / worker). Returns the held fd.

    Raises BlockingIOError if a shared lock (live) is held."""
    path = lock_file()
    fd = _open(path)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        _blocked(path, fd, "exclusive", "live")
    return fd


def _inode_of_fd(fd):
    return os.fstat(fd).st_ino


def verify_inherited_exclusive(fd):
    """Check an inherited fd (passed via pass_fds) really refers to the
    configured lock file AND already holds an exclusive lock on it.

    Returns True. Raises ValueError (wrong file) or BlockingIOError
    (no/blocked exclusive lock)."""
    path = lock_file()
    try:
        fd_stat = os.fstat(fd)
    except OSError as e:
        raise ValueError(f"cannot fstat inherited lock fd {fd}: {e}")
    file_stat = os.stat(path)
    if not (fd_stat.st_ino == file_stat.st_ino and fd_stat.st_dev == file_stat.st_dev):
        raise ValueError(
            f"inherited lock fd {fd} does not refer to the configured lock file {path}")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise BlockingIOError(
            f"EAGAIN: inherited lock fd {fd} on {path} does not hold the exclusive lock "
            f"(a live mode may hold a shared lock). Stop the other mode and retry.")
    return True
