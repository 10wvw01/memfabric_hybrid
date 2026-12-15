# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Terminal progress for the parent process and case notifications from its first local rank."""

import importlib
import os
import shutil
import sys
import threading
import time

from .output import format_size


def _noop(*_args):
    pass


def progress_reporter(queue, local_index):
    if local_index != 0:
        return _noop

    def report(event, direction=None, block_size=None):
        queue.put({"type": "progress", "event": event, "direction": direction, "block_size": block_size})

    return report


def _format_elapsed(elapsed):
    if elapsed < 60:
        return f"{elapsed:.1f}s"
    minutes, seconds = divmod(int(elapsed), 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{seconds:02d}s"


class ProgressBar:
    def __init__(self, total, log_level=None, stream=None, clock=time.monotonic, columns=None):
        self.total = max(0, total)
        self.stream = sys.stderr if stream is None else stream
        self.clock = clock
        self.columns = columns
        self.enabled = (
            log_level != 0
            and bool(getattr(self.stream, "isatty", None) and self.stream.isatty())
            and os.environ.get("TERM", "").lower() != "dumb"
        )
        try:
            "█░⠋".encode(getattr(self.stream, "encoding", None) or "utf-8")
            self.full, self.empty, self.spinner = "█", "░", "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        except (UnicodeEncodeError, LookupError):
            self.full, self.empty, self.spinner = "#", ".", "|/-\\"
        self.started = None
        self._lock = threading.RLock()
        self.frame = 0
        self.done = 0
        self.label = None

    def open_relay(self, ctx, worker):
        if self.enabled and os.name == "posix":
            worker_ref = _importable_worker(worker)
            if worker_ref:
                return OutputRelay(self, worker_ref, ctx.Pipe(duplex=False), ctx.Pipe(duplex=False))
        return _DirectRelay()

    def start(self):
        with self._lock:
            if self.enabled:
                self.started = self.clock()
                self._render()

    def handle(self, message):
        with self._lock:
            if self.started is None:
                return
            event = message["event"]
            if event == "case_start":
                self.label = f"{message['direction']} {format_size(message['block_size'])}"
            elif event == "case_done":
                self.done = min(self.done + 1, self.total)
            elif event == "finishing":
                self.label = "Finishing..."
            self.tick()

    def tick(self):
        with self._lock:
            if self.started is not None:
                self._render(advance_spinner=True)

    def _render(self, advance_spinner=False):
        columns = self.columns if self.columns is not None else shutil.get_terminal_size((80, 24)).columns
        limit = max(1, columns - 1)
        elapsed = _format_elapsed(self.clock() - self.started)
        prefix = "[benchmark] "
        if self.label is None:
            if advance_spinner:
                self.frame = (self.frame + 1) % len(self.spinner)
            line = f"{prefix}{self.spinner[self.frame]} Initializing... | {elapsed}"
        else:
            percent = self.done * 100 // self.total if self.total else 0
            status = f"{self.done}/{self.total} ({percent:3d}%) | {self.label} | {elapsed}"
            width = min(20, limit - len(prefix) - len(status) - 3)
            bar = ""
            if width > 0:
                filled = self.done * width // self.total if self.total else 0
                bar = f"[{self.full * filled}{self.empty * (width - filled)}] "
            line = f"{prefix}{bar}{status}"
        self.stream.write(f"\r{line[:limit]}\033[K")
        self.stream.flush()

    def clear(self):
        with self._lock:
            if self.started is not None:
                self.stream.write("\r\033[K")
                self.stream.flush()
                self.started = None

    def write_line(self, target, data: bytes):
        with self._lock:
            if self.started is not None:
                self.stream.write("\r\033[K")
                self.stream.flush()
            if hasattr(target, "buffer"):
                target.buffer.write(data)
            else:
                target.write(data.decode(getattr(target, "encoding", None) or "utf-8", errors="replace"))
            target.flush()
            if self.started is not None:
                self._render()


def _importable_worker(worker):
    mod = getattr(worker, "__module__", None)
    name = getattr(worker, "__name__", None)
    if mod and name and getattr(sys.modules.get(mod), name, None) is worker:
        return mod, name
    return None


def _run_worker_redirected(module_name, func_name, out_conn, err_conn, worker_args):
    for conn, dest in ((out_conn, 1), (err_conn, 2)):
        fd = conn.fileno()
        if fd != dest:
            os.dup2(fd, dest)
        if fd not in (1, 2):
            conn.close()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    module = importlib.import_module(module_name)
    return getattr(module, func_name)(*worker_args)


class _DirectRelay:
    close_worker_ends = finish = _noop

    def process(self, ctx, worker, args):
        return ctx.Process(target=worker, args=args)


class OutputRelay:
    def __init__(self, progress, worker_ref, out_pipe, err_pipe):
        self.worker_ref = worker_ref
        out_r, self.out_w = out_pipe
        err_r, self.err_w = err_pipe
        self.threads = []
        for reader, target in ((out_r, sys.stdout), (err_r, sys.stderr)):
            if isinstance(reader, int):
                fd = reader
            else:
                fd = os.dup(reader.fileno())
                reader.close()
            thread = threading.Thread(target=self._read, args=(fd, progress, target), daemon=True)
            thread.start()
            self.threads.append(thread)

    @staticmethod
    def _read(fd, progress, target):
        with os.fdopen(fd, "rb") as reader:
            for line in reader:
                progress.write_line(target, line)

    def process(self, ctx, worker, args):
        return ctx.Process(target=_run_worker_redirected, args=(*self.worker_ref, self.out_w, self.err_w, args))

    def close_worker_ends(self):
        for writer in (self.out_w, self.err_w):
            if isinstance(writer, int):
                os.close(writer)
            elif writer is not None:
                writer.close()
        self.out_w = self.err_w = None

    def finish(self, timeout=2.0):
        self.close_worker_ends()
        deadline = time.monotonic() + timeout
        for thread in self.threads:
            thread.join(max(0, deadline - time.monotonic()))
