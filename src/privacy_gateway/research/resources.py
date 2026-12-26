import argparse
import fcntl
import os
import sys
from contextlib import contextmanager
from pathlib import Path


def thread_count(value):
    threads = int(value)
    if threads < 1:
        raise argparse.ArgumentTypeError("Thread count must be positive")
    return threads


def lower_cli_priority():
    priority = os.getpriority(os.PRIO_PROCESS, 0)
    if priority < 10:
        os.setpriority(os.PRIO_PROCESS, 0, 10)


@contextmanager
def evaluation_slot():
    directory = Path.home() / ".cache" / "local-privacy" / "research"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
    with os.fdopen(os.open(directory / "evaluation.lock", flags, 0o600), "r+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Ожидаю завершения другого замера Local Privacy.", file=sys.stderr, flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield
