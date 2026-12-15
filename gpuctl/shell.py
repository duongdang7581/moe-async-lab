"""Chạy lệnh hệ thống. Mọi lệnh của gpuctl đều đi qua đây, nên có thể thay bằng bộ mô phỏng."""
from __future__ import annotations

import os
import platform
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Result:
    rc: int
    out: str
    err: str


class CommandError(RuntimeError):
    def __init__(self, argv, result):
        self.argv, self.result = argv, result
        msg = (result.err or result.out).strip()
        super().__init__(f"lệnh lỗi (mã {result.rc}): {shlex.join(argv)}\n  {msg[:500]}")


def describe(argv, env=None, input=None):
    prefix = " ".join(f"{k}={v}" for k, v in (env or {}).items())
    text = f"{prefix} {shlex.join(argv)}".strip()
    return f"echo {shlex.quote(input.strip())} | {text}" if input else text


class RealShell:
    simulated = False

    def __init__(self, echo=print, verbose=False):
        self.echo, self.verbose = echo, verbose

    def platform(self):
        system = platform.system()
        wsl = False
        if system == "Linux":
            try:
                wsl = "microsoft" in Path("/proc/version").read_text().lower()
            except OSError:
                pass
        return {"os": system, "wsl": wsl, "mps_control": shutil.which("nvidia-cuda-mps-control"),
                "is_root": hasattr(os, "geteuid") and os.geteuid() == 0}

    def run(self, argv, *, input=None, env=None, check=True, mutate=False):
        if mutate or self.verbose:
            self.echo(f"  $ {describe(argv, env, input)}")
        full_env = {**os.environ, **env} if env else None
        try:
            proc = subprocess.run(argv, input=input, env=full_env, capture_output=True, text=True)
            result = Result(proc.returncode, proc.stdout, proc.stderr)
        except FileNotFoundError:
            result = Result(127, "", f"không tìm thấy lệnh {argv[0]}")
        if check and result.rc != 0:
            raise CommandError(argv, result)
        return result

    def makedirs(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)

    def exists(self, path):
        return Path(path).exists()
