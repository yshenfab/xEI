from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from core.system_components import ComponentSpec


@dataclass
class ManagedProcess:
    process: subprocess.Popen[Any]
    log_stream: Any


class ProcessSupervisor:
    """Own OS process lifecycle; robot mode policy remains outside this class."""

    def __init__(
        self,
        *,
        specs: dict[str, ComponentSpec],
        workdir: Path,
        log_dir: Path,
        snapshot: Callable[[], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.specs = specs
        self.workdir = workdir
        self.log_dir = log_dir
        self.snapshot = snapshot or system_process_snapshot
        self.managed: dict[str, ManagedProcess] = {}

    def is_running(self, name: str) -> bool:
        return bool(matching_processes(self.snapshot(), self.specs[name]))

    def start(self, name: str) -> None:
        spec = self.specs[name]
        if spec.externally_managed:
            raise RuntimeError(
                f"{name} 由机器级控制权威管理；Robot Agent 禁止启动该进程"
            )
        log_path = self.log_dir / f"{name}.log"
        stream = log_path.open("a", encoding="utf-8")
        stream.write(
            f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"start: {' '.join(spec.argv)}\n"
        )
        stream.flush()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        process = subprocess.Popen(
            list(spec.argv),
            cwd=self.workdir,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.managed[name] = ManagedProcess(process=process, log_stream=stream)
        time.sleep(0.35)
        return_code = process.poll()
        if return_code is None:
            return
        stream.close()
        self.managed.pop(name, None)
        raise RuntimeError(
            f"{name} 启动失败，退出码 {return_code}；请查看 {log_path}"
        )

    def stop(self, name: str, *, include_external: bool) -> bool:
        spec = self.specs.get(name)
        if spec is None:
            return False
        if spec.externally_managed:
            return False
        matches = matching_processes(self.snapshot(), spec)
        managed = self.managed.get(name)
        managed_pid = managed.process.pid if managed is not None else None
        targets = [
            item
            for item in matches
            if include_external
            or (managed_pid is not None and item["pid"] == managed_pid)
        ]
        if not targets:
            return False

        groups = _process_groups(targets)
        _signal_groups(groups, signal.SIGINT)
        wait_for_process_groups(groups, timeout_s=4.0)
        _signal_groups(
            {group for group in groups if process_group_exists(group)},
            signal.SIGTERM,
        )
        self.reap()
        return True

    def reap(self) -> None:
        for name, managed in list(self.managed.items()):
            if managed.process.poll() is None:
                continue
            try:
                managed.log_stream.close()
            finally:
                self.managed.pop(name, None)


def system_process_snapshot() -> list[dict[str, Any]]:
    completed = subprocess.run(
        ["ps", "-eo", "pid=,ppid=,sid=,args="],
        capture_output=True,
        text=True,
        timeout=4.0,
        check=False,
    )
    rows: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) != 4:
            continue
        try:
            pid, ppid, sid = (int(parts[index]) for index in range(3))
        except ValueError:
            continue
        rows.append({"pid": pid, "ppid": ppid, "sid": sid, "args": parts[3]})
    return rows


def matching_processes(
    snapshot: list[dict[str, Any]], spec: ComponentSpec
) -> list[dict[str, Any]]:
    return [
        item
        for item in snapshot
        if not is_command_wrapper(str(item.get("args", "")))
        and all(token in str(item.get("args", "")) for token in spec.signature)
    ]


def is_command_wrapper(args: str) -> bool:
    """Reject shells whose command string merely mentions a component command."""

    executable = str(args).strip().split(None, 1)[0] if str(args).strip() else ""
    executable_name = Path(executable.strip("[]")).name
    return executable_name in {
        "bash",
        "dash",
        "env",
        "fish",
        "setsid",
        "sh",
        "ssh",
        "sshd",
        "sudo",
        "systemd-run",
        "timeout",
        "zsh",
    }


def process_group_exists(group: int) -> bool:
    try:
        os.killpg(group, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def wait_for_process_groups(groups: set[int], *, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    remaining = set(groups)
    while remaining and time.monotonic() < deadline:
        remaining = {
            group for group in remaining if process_group_exists(group)
        }
        if remaining:
            time.sleep(0.1)


def _process_groups(targets: list[dict[str, Any]]) -> set[int]:
    groups: set[int] = set()
    for item in targets:
        try:
            groups.add(os.getpgid(int(item["pid"])))
        except ProcessLookupError:
            continue
    return groups


def _signal_groups(groups: set[int], signal_number: int) -> None:
    for group in groups:
        try:
            os.killpg(group, signal_number)
        except ProcessLookupError:
            continue
