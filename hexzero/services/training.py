"""Training runs as independent processes: start, stop, kill, switch device."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import load_config
from ..pipeline import STATUS_FILE, STOP_FILE, TEMPLATE_FILE, write_json_atomic
from ..runtime import cli_command, is_frozen
from ..templates import TemplateError, TemplateStore
from .common import ServiceError, check_device, console_errors, pid_alive, psutil, read_json, read_jsonl, training_process
from .workspace import Workspace


def lower_priority(pid: int) -> None:
    """Run training below normal priority (POSIX: nice 10; Windows: set at creation). Training uses every
    core; at normal priority its self-play workers would make the window and the rest of the computer
    sluggish. With nothing else running it is as fast as before. The self-play workers start seconds later
    (after PyTorch is imported) and inherit the priority."""
    if sys.platform == "win32" or psutil is None:
        return
    try:
        proc = psutil.Process(pid)
        proc.nice(max(proc.nice(), 10))
    except (psutil.Error, OSError):
        pass  # not essential


@dataclass
class TrainingProcess:
    run_name: str
    process: subprocess.Popen
    started: float
    command: list[str]
    killed: bool = False


class TrainingManager:
    """Starts training runs as independent processes (they keep running if the GUI is closed)."""

    def __init__(self, ws: Workspace):
        self.ws = ws
        self.procs: dict[str, TrainingProcess] = {}
        self._lock = threading.Lock()
        self.pending_device: dict[str, str] = {}  # run -> device to resume on once it has stopped

    def _launched_alive(self, run_name: str) -> bool:
        p = self.procs.get(run_name)
        return p is not None and p.process.poll() is None

    def start(self, template: str | None, run_name: str, resume: bool, overrides: list[str]) -> dict:
        """Start (or resume) ``run_name`` from the template named ``template`` plus overrides."""
        run = self.ws.run_dir(run_name)
        with self._lock:
            status = self.ws.run_status(run) if run.exists() else {}
            if status.get("state") in ("running", "active") or self._launched_alive(run_name):
                raise ServiceError(f"run {run_name!r} is already running", 409)
            if (run / "checkpoints" / "latest.pt").exists() and not resume:
                raise ServiceError(f"run {run_name!r} already exists: enable 'resume' or choose another name", 409)
            # A run stopped before its first iteration ended (e.g. a device switch right after the start)
            # has its settings but no checkpoint yet: "resume" starts it again from those settings.
            if resume and not (run / "checkpoints" / "latest.pt").exists() and not (run / "config.json").exists():
                raise ServiceError(f"run {run_name!r} has no checkpoint to resume from", 409)
            items = [s.strip() for s in [f"run_name={run_name}", f"runs_dir={self.ws.runs_dir.as_posix()}",
                                         *overrides] if s.strip()]
            for item in items:
                if "=" not in item:
                    raise ServiceError(f"override must look like section.key=value: {item!r}")
            # A resumed run continues from its own stored configuration (overrides on top), not from
            # whichever template happens to be selected: hidden settings such as the network shape
            # must match the checkpoint.
            base: Path | None = None
            if resume and (run / "config.json").exists():
                base = run / "config.json"
            elif template:
                try:
                    base = TemplateStore(self.ws.root).path(template)
                except TemplateError as exc:
                    raise ServiceError(str(exc), exc.status) from exc
            try:  # validate here so that mistakes are reported at once instead of in a log file
                cfg = load_config(base, items)
            except Exception as exc:
                raise ServiceError(f"invalid configuration: {exc}") from exc
            cmd = [*cli_command(), "train", "--root", str(self.ws.root)]
            if base is not None and resume:
                cmd += ["--config", str(base)]
            elif base is not None:
                cmd += ["--template", template]
            for item in items:
                cmd += ["--set", item]
            if resume:
                cmd.append("--resume")
            run.mkdir(parents=True, exist_ok=True)
            (run / STOP_FILE).unlink(missing_ok=True)
            if not resume:  # lets the GUI list and monitor the run from the first second
                write_json_atomic(run / "config.json", cfg.to_dict())
                if template:
                    write_json_atomic(run / TEMPLATE_FILE, {"template": template, "created": time.time()})
                else:
                    (run / TEMPLATE_FILE).unlink(missing_ok=True)
            console = open(run / "console.log", "a", encoding="utf-8")
            console.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
            console.flush()
            kwargs: dict[str, Any] = {}
            if sys.platform == "win32":
                # own process group (for stopping), no console window popping up, and a lower priority
                # (inherited by the self-play workers) so the window and the computer stay responsive
                kwargs["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                                           | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            else:
                kwargs["start_new_session"] = True  # own process group: kill reaches every worker
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            if not is_frozen():  # the child must import this hexzero, also with --root elsewhere
                package_root = str(Path(__file__).resolve().parents[2])
                env["PYTHONPATH"] = os.pathsep.join(p for p in (package_root, env.get("PYTHONPATH")) if p)
            try:
                proc = subprocess.Popen(cmd, cwd=self.ws.root, stdout=console, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, env=env, **kwargs)
            finally:
                console.close()
            lower_priority(proc.pid)
            # Until the pipeline writes its own status (after importing torch etc.) the run is "launching".
            metrics = read_jsonl(run / "metrics.jsonl") if resume else []
            write_json_atomic(run / STATUS_FILE, {
                "run_name": run_name, "pid": proc.pid, "started": time.time(), "updated": time.time(),
                "state": "running", "phase": "launching", "phase_started": time.time(),
                "iterations": cfg.train.iterations, "board_size": cfg.game.board_size,
                "iteration": metrics[-1]["iteration"] + 1 if metrics else 0})
            entry = TrainingProcess(run_name, proc, time.time(), cmd)
            self.procs[run_name] = entry
        threading.Thread(target=self._watch, args=(run, entry), daemon=True, name=f"watch-{run_name}").start()
        return {"run": run_name, "pid": proc.pid, "command": cmd}

    def _watch(self, run: Path, entry: TrainingProcess) -> None:
        """Reap the process when it ends; record a crash that the pipeline could not report itself."""
        code = entry.process.wait()
        if entry.killed:
            return  # stop() writes the final status
        status = read_json(run / STATUS_FILE, {}) or {}
        if status.get("pid") == entry.process.pid and status.get("state") == "running":
            errors = console_errors(run / "console.log")
            status.update({"state": "error", "phase": "", "updated": time.time(),
                           "error": (errors[-1] if errors else f"the training process exited with code {code}")})
            write_json_atomic(run / STATUS_FILE, status)

    def switch_device(self, run_name: str, device: str) -> dict:
        """Move a running run to another device: stop it after the current iteration, then resume it
        with ``device`` (the GUI must stay open until the restart)."""
        check_device(device)
        run = self.ws.run_dir(run_name)
        status = self.ws.run_status(run) if run.exists() else {}
        if status.get("state") != "running":
            raise ServiceError("this run is not running: choose the device in the form and resume it", 409)
        if status.get("phase") == "launching":
            raise ServiceError("the run is still starting; try again in a few seconds", 409)
        with self._lock:
            already = run_name in self.pending_device
            self.pending_device[run_name] = device
        (run / STOP_FILE).touch()
        if not already:
            threading.Thread(target=self._restart_when_stopped, args=(run_name,), daemon=True,
                             name=f"switch-{run_name}").start()
        return {"run": run_name, "device": device, "restart": "after the current iteration"}

    def _restart_when_stopped(self, run_name: str) -> None:
        try:
            self._restart_loop(run_name)
        except Exception as exc:  # never fail silently: the run would just stay stopped
            with self._lock:
                device = self.pending_device.pop(run_name, None)
            run = self.ws.run_dir(run_name)
            status = read_json(run / STATUS_FILE, {}) or {}
            status["error"] = f"could not restart on {device}: {type(exc).__name__}: {exc}"
            write_json_atomic(run / STATUS_FILE, status)

    def _restart_loop(self, run_name: str) -> None:
        run = self.ws.run_dir(run_name)
        stopped_since = None
        while True:
            time.sleep(1.0)
            if run_name not in self.pending_device:
                return  # cancelled (killed)
            status = self.ws.run_status(run)
            if status.get("state") == "running":
                continue
            launched = self.procs.get(run_name)
            if launched is not None and launched.process.poll() is None:
                # The status says stopped, but the process is still shutting down. Its checkpoint and
                # status are written, so a process that does not end within a minute is ended.
                stopped_since = stopped_since or time.monotonic()
                if time.monotonic() - stopped_since < 60:
                    continue
                launched.killed = True
                launched.process.kill()
                launched.process.wait(timeout=10)
            with self._lock:
                device = self.pending_device.pop(run_name, None)
            if device is None:
                return
            if status.get("state") != "stopped":
                return  # finished or failed: nothing to continue
            try:
                self.start(None, run_name, True, [f"device={device}"])
            except ServiceError as exc:
                status = read_json(run / STATUS_FILE, {}) or {}
                status["error"] = f"could not restart on {device}: {exc}"
                write_json_atomic(run / STATUS_FILE, status)
            return

    def stop(self, run_name: str, force: bool = False) -> dict:
        run = self.ws.run_dir(run_name)
        with self._lock:  # an explicit stop or kill cancels a pending device switch
            self.pending_device.pop(run_name, None)
        status = read_json(run / STATUS_FILE, {}) or {}
        if not force:
            if status.get("state") != "running" or not pid_alive(status):
                raise ServiceError("this run is not running", 409)
            (run / STOP_FILE).touch()
            return {"run": run_name, "stopping": "after the current iteration"}
        if psutil is None:
            raise ServiceError("kill needs the 'psutil' package (pip install psutil)", 500)
        proc = training_process(status) if status.get("state") == "running" else None
        launched = self.procs.get(run_name)
        if proc is None and launched is not None and launched.process.poll() is None:
            try:  # launched by this GUI but the status file is not (yet) ours
                proc = psutil.Process(launched.process.pid)
            except psutil.Error:
                proc = None
        killed = None
        if proc is not None:
            killed = proc.pid
            if launched is not None and launched.process.pid == proc.pid:
                launched.killed = True
            kill_tree(proc)
            if launched is not None and launched.process.pid == proc.pid:
                try:
                    launched.process.wait(timeout=5)  # reap: no zombie, no stale "running"
                except subprocess.TimeoutExpired:
                    pass
        (run / STOP_FILE).unlink(missing_ok=True)
        status = read_json(run / STATUS_FILE, {}) or {}  # re-read: the process may have written it
        if status:
            status.update({"state": "stopped", "phase": "", "updated": time.time(), "killed": True})
            write_json_atomic(run / STATUS_FILE, status)
        return {"run": run_name, "killed": killed}


def kill_tree(proc) -> None:
    """Kill a training process and all its workers, and wait until they are gone.

    The parent is frozen first so that its process pool cannot replace killed workers or
    write a misleading status file in between."""
    try:
        procs = [proc]
        try:
            proc.suspend()
        except psutil.Error:
            pass
        procs += proc.children(recursive=True)
        if os.name == "posix":
            try:  # runs launched by the GUI lead their own process group
                if os.getpgid(proc.pid) == proc.pid:
                    os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        for p in reversed(procs):  # workers first, the (frozen) parent last
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(procs, timeout=5)
        if alive:
            raise ServiceError(f"could not kill process(es) {[p.pid for p in alive]}", 500)
    except psutil.NoSuchProcess:
        pass
    except psutil.AccessDenied as exc:
        raise ServiceError(f"not allowed to kill process {exc.pid}", 403) from exc
