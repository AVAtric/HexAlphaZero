"""Backend services for the GUI: run discovery, training processes, analysis and match jobs.

Everything here is independent of the web framework so it can be tested directly.
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..arena import MatchResult, Player, play_match
from ..config import MCTSConfig, ModelConfig, config_from_dict, load_config, validate
from ..evaluator import NeuralEvaluator, RolloutEvaluator
from ..game import HexState
from ..mcts import MCTS
from ..network import HexNet
from .. import advisor
from ..learning import LearningEngine, changes_for
from ..pipeline import STATUS_FILE, STOP_FILE, TEMPLATE_FILE, write_json_atomic
from ..templates import TemplateError, TemplateStore, flatten, schema
from ..utils import load_checkpoint

try:
    import psutil
except ImportError:  # psutil is optional: only needed to force-stop a training run
    psutil = None

RANDOM = "random"
ROLLOUT = "rollout"


DEVICES = ("auto", "cpu", "mps", "cuda")


def available_devices() -> list[str]:
    """Compute devices usable on this machine (besides "auto")."""
    out = ["cpu"]
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        out.append("mps")
    if torch.cuda.is_available():
        out.append("cuda")
    return out


def check_device(name: str, allow_auto: bool = True) -> str:
    if name not in DEVICES or (name == "auto" and not allow_auto):
        raise ServiceError(f"unknown device {name!r}")
    if name != "auto" and name not in available_devices():
        raise ServiceError(f"device {name!r} is not available on this machine "
                           f"(available: {', '.join(available_devices())})")
    return name


class ServiceError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:  # a partially written last line
                        pass
    except OSError:
        pass
    return rows


def _tail(path: Path, lines: int) -> list[str]:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 200 * lines))
            data = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return data.splitlines()[-lines:]


def _training_process(status: dict):
    """The live process recorded in a run's status file, or None if it no longer exists.

    Guards against PID reuse (e.g. after a reboot): the process must have been created
    before the run wrote its start time."""
    pid = status.get("pid")
    if not pid or psutil is None:
        return None
    try:
        proc = psutil.Process(int(pid))
        if proc.status() == psutil.STATUS_ZOMBIE:
            return None
        started = status.get("started")
        if started is not None and proc.create_time() > float(started) + 2.0:
            return None
        return proc
    except (psutil.Error, ValueError, TypeError):
        return None


def _pid_alive(status: dict) -> bool:
    if not status.get("pid"):
        return False
    if psutil is None:
        return True  # unknown without psutil: trust status.json
    return _training_process(status) is not None


def _console_errors(path: Path) -> list[str]:
    """The traceback (if any) printed to console.log by the most recent launch."""
    lines = _tail(path, 400)
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].startswith("=== "):  # header written at every launch
            lines = lines[i + 1:]
            break
    for i, ln in enumerate(lines):
        if ln.startswith("Traceback") or ln.startswith("error:"):
            return lines[i:]
    return []


def _jsonable(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class Workspace:
    """File-system view of the project: templates, runs, checkpoints and stored games."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.runs_dir = self.root / "runs"
        self.pretrained_dir = self.root / "pretrained"
        self.saved_games_dir = self.root / "saved_games"
        self._ckpt_meta: dict[str, tuple[float, dict]] = {}

    # ---------------------------------------------------------------- safety
    def resolve(self, rel: str) -> Path:
        """Resolve a path relative to the project root, refusing anything outside it."""
        path = (self.root / rel).resolve()
        if path != self.root and self.root not in path.parents:
            raise ServiceError("path outside the project", 403)
        return path

    def rel(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def run_dir(self, name: str) -> Path:
        if not name or any(ch in name for ch in "/\\:") or name.startswith("."):
            raise ServiceError(f"invalid run name {name!r}")
        return self.runs_dir / name

    def templates_in_use(self) -> dict[str, list[str]]:
        """Template name -> runs started from it that are running now."""
        out: dict[str, list[str]] = {}
        if not self.runs_dir.exists():
            return out
        for run in self.runs_dir.iterdir():
            origin = _read_json(run / TEMPLATE_FILE, {}) or {}
            if origin.get("template") and (run / STATUS_FILE).exists():
                if self.run_status(run).get("state") in ("running", "active"):
                    out.setdefault(origin["template"], []).append(run.name)
        return out

    # ------------------------------------------------------------------ runs
    def run_status(self, run: Path) -> dict:
        status = _read_json(run / STATUS_FILE, {}) or {}
        state = status.get("state", "unknown")
        if state == "running" and not _pid_alive(status):
            if status.get("phase") == "launching":
                state = "error"
                status.setdefault("error", "the training process exited during start-up (see the log)")
            else:
                state = "interrupted"  # crashed, killed outside the GUI, or the machine restarted
            status["phase"] = ""
        if state == "unknown":  # run created before status files existed
            metrics = _read_jsonl(run / "metrics.jsonl")
            cfg = _read_json(run / "config.json", {}) or {}
            done = metrics[-1]["iteration"] + 1 if metrics else 0
            if done >= cfg.get("train", {}).get("iterations", 1 << 30):
                state = "finished"
            else:
                # Written by an older version (no status file, ignores stop requests): call it
                # "active" if its log changed recently, so the GUI does not offer stop controls.
                log = run / "train.log"
                recent = log.exists() and time.time() - log.stat().st_mtime < 600
                state = "active" if recent else "idle"
                status["legacy"] = True
        status["state"] = state
        status["stop_requested"] = (run / STOP_FILE).exists()
        return status

    def runs(self) -> list[dict]:
        out = []
        if not self.runs_dir.exists():
            return out
        for run in sorted(self.runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not run.is_dir() or not (run / "config.json").exists():
                continue
            cfg = _read_json(run / "config.json", {}) or {}
            metrics = _read_jsonl(run / "metrics.jsonl")
            last = metrics[-1] if metrics else {}
            evals = [m for m in metrics if "eval/vs_best_score" in m]
            out.append(_jsonable({
                "name": run.name,
                "board_size": cfg.get("game", {}).get("board_size"),
                "iterations": cfg.get("train", {}).get("iterations"),
                "completed": (last.get("iteration", -1) + 1) if last else 0,
                "status": self.run_status(run),
                "last": {k: last.get(k) for k in ("train/loss", "train/policy_loss", "train/value_loss",
                                                  "selfplay/avg_game_length", "iteration_seconds")},
                "last_eval": {k: evals[-1].get(k) for k in ("eval/vs_best_score", "eval/vs_rollout_score")}
                if evals else None,
                "modified": run.stat().st_mtime,
                "model": cfg.get("model"),
            }))
        return out

    def run_detail(self, name: str) -> dict:
        run = self.run_dir(name)
        if not (run / "config.json").exists():
            raise ServiceError(f"run {name!r} not found", 404)
        return _jsonable({
            "name": name,
            "config": _read_json(run / "config.json", {}),
            "status": self.run_status(run),
            "metrics": _read_jsonl(run / "metrics.jsonl"),
            "checkpoints": [self.checkpoint_info(p) for p in sorted((run / "checkpoints").glob("*.pt"))],
            "games": self.game_files(run / "games"),
        })

    def run_log(self, name: str, lines: int = 200) -> list[str]:
        run = self.run_dir(name)
        log = _tail(run / "train.log", lines)
        errors = _console_errors(run / "console.log")
        return log + (["", "--- error output of the last launch (console.log) ---", *errors] if errors else [])

    # ----------------------------------------------------------- checkpoints
    def checkpoint_info(self, path: Path) -> dict:
        key = str(path)
        mtime = path.stat().st_mtime
        cached = self._ckpt_meta.get(key)
        if cached is None or cached[0] != mtime:
            try:
                ckpt = load_checkpoint(path, "cpu")
                meta = {"iteration": ckpt.get("iteration"),
                        "board_size": ckpt.get("config", {}).get("game", {}).get("board_size"),
                        "model": ckpt.get("model_config")}
            except Exception as exc:
                meta = {"error": str(exc)}
            cached = (mtime, meta)
            self._ckpt_meta[key] = cached
        info = {"path": self.rel(path), "name": path.stem, "modified": mtime, **cached[1]}
        parent = path.parent.parent.name if path.parent.name == "checkpoints" else path.parent.name
        info["label"] = f"{parent}/{path.stem}"
        return info

    def checkpoints(self) -> list[dict]:
        paths = list(self.pretrained_dir.glob("*.pt"))
        if self.runs_dir.exists():
            paths += list(self.runs_dir.glob("*/checkpoints/*.pt"))
        infos = [self.checkpoint_info(p) for p in paths]
        order = {"best": 0, "latest": 1}
        infos.sort(key=lambda i: (i["label"].split("/")[0], order.get(i["name"], 2), i["name"]))
        return infos

    # ------------------------------------------------------------------ games
    def game_files(self, folder: Path) -> list[dict]:
        out = []
        if not folder.exists():
            return out
        for p in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            data = _read_json(p, {}) or {}
            games = data.get("games", [])
            out.append({"path": self.rel(p), "name": p.stem, "kind": data.get("kind", "?"),
                        "iteration": data.get("iteration"), "board_size": data.get("board_size"),
                        "count": len(games), "title": data.get("title", p.stem),
                        "modified": p.stat().st_mtime})
        return out

    def library(self) -> list[dict]:
        out = self.game_files(self.saved_games_dir)
        if self.runs_dir.exists():
            for run in self.runs_dir.iterdir():
                for item in self.game_files(run / "games"):
                    item["run"] = run.name
                    out.append(item)
        out.sort(key=lambda i: i["modified"], reverse=True)
        return out

    def load_games(self, rel: str) -> dict:
        path = self.resolve(rel)
        if path.suffix != ".json" or not path.exists():
            raise ServiceError("game file not found", 404)
        return _read_json(path, {}) or {}

    def save_games(self, kind: str, title: str, board_size: int, games: list[dict], extra: dict | None = None) -> str:
        self.saved_games_dir.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = self.saved_games_dir / f"{kind}_{stamp}_{uuid.uuid4().hex[:4]}.json"
        write_json_atomic(path, {"kind": kind, "title": title, "board_size": board_size,
                                 "created": time.time(), "games": games, **(extra or {})})
        return self.rel(path)


# ===================================================================== templates + learning
class TemplateService:
    """Templates with their estimates and checks, the learning engine, and automatic adaptation."""

    def __init__(self, ws: Workspace):
        self.ws = ws
        self.store = TemplateStore(ws.root)
        self.learning = LearningEngine(ws.root)
        self._hardware: dict | None = None
        self._lock = threading.Lock()

    def _wrap(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except TemplateError as exc:
            raise ServiceError(str(exc), exc.status) from exc

    def knowledge(self) -> dict:
        if self._hardware is None:
            self._hardware = advisor.hardware()
        return {**self.learning.knowledge(), "hardware": self._hardware}

    def _enrich(self, tpl: dict, knowledge: dict, in_use: dict[str, list[str]], changes: list[dict]) -> dict:
        tpl = dict(tpl)
        tpl["in_use_by"] = in_use.get(tpl["name"], [])
        tpl["deletable"] = not tpl["base"] and not tpl["in_use_by"]
        tpl["adaptations"] = [c for c in changes if c.get("template") == tpl["name"]]
        if "values" in tpl:
            est = advisor.estimate(tpl["values"], knowledge)
            tpl["estimate"] = est
            tpl["checks"] = advisor.check(tpl["values"], knowledge, est)
        return tpl

    def list(self) -> list[dict]:
        knowledge = self.knowledge()
        adapted = self.auto_adapt(knowledge)
        in_use, changes = self.ws.templates_in_use(), self.learning.changes()
        items = [self._enrich(t, knowledge, in_use, changes) for t in self.store.list()]
        return _jsonable({"templates": items, "adapted_now": adapted})

    def get(self, name: str) -> dict:
        knowledge = self.knowledge()
        tpl = self._wrap(self.store.read, name)
        return _jsonable(self._enrich(tpl, knowledge, self.ws.templates_in_use(), self.learning.changes()))

    def schema(self) -> dict:
        return {"fields": schema(), "goals": advisor.GOALS}

    def create(self, name: str, values: dict, description: str, adaptive: bool, wizard: dict | None) -> dict:
        self._wrap(self.store.create, name, values, description, adaptive, wizard)
        return self.get(name)

    def update(self, name: str, values: dict | None, description: str | None, adaptive: bool | None,
               text: str | None) -> dict:
        self._wrap(self.store.update, name, values, description, adaptive, text)
        return self.get(name)

    def copy(self, name: str, new_name: str) -> dict:
        self._wrap(self.store.copy, name, new_name)
        return self.get(new_name)

    def delete(self, name: str) -> dict:
        self._wrap(self.store.delete, name, self.ws.templates_in_use().get(name, []))
        return {"deleted": name}

    def evaluate(self, values: dict) -> dict:
        """Estimate and checks for unsaved values (live feedback in the editor)."""
        try:
            cfg = config_from_dict(values)
            validate(cfg)
        except Exception as exc:
            return {"error": str(exc)}
        knowledge = self.knowledge()
        est = advisor.estimate(cfg.to_dict(), knowledge)
        return _jsonable({"estimate": est, "checks": advisor.check(cfg.to_dict(), knowledge, est)})

    def wizard(self, answers: dict) -> dict:
        try:
            return _jsonable(advisor.wizard(answers, self.knowledge()))
        except (ValueError, KeyError, TypeError) as exc:
            raise ServiceError(str(exc)) from exc

    # ------------------------------------------------------------- adaptation
    def apply(self, name: str, changes: dict[str, Any], reason: str, source: str = "manual",
              insight: str | None = None) -> dict:
        before_tpl = self._wrap(self.store.read, name)
        if "error" in before_tpl:
            raise ServiceError(before_tpl["error"])
        if self.ws.templates_in_use().get(name):
            raise ServiceError(f"{name!r} is used by a running run; change it after the run", 409)
        before = flatten(before_tpl["values"])
        self._wrap(self.store.set_values, name, changes)
        entry = self.learning.log_change({"template": name, "source": source, "insight": insight,
                                          "reason": reason, "before": {k: before.get(k) for k in changes},
                                          "after": changes})
        return {"change": entry, "template": self.get(name)}

    def auto_adapt(self, knowledge: dict | None = None) -> list[dict]:
        """Apply 'certain' insights to adaptive templates that no running run uses. Each insight is
        applied at most once per template; reverting it keeps it from coming back."""
        if not self.learning.settings().get("auto_adapt", True):
            return []
        knowledge = knowledge or self.knowledge()
        certain = [i for i in knowledge["insights"] if i["confidence"] == "certain"]
        if not certain:
            return []
        applied = []
        with self._lock:
            done = {(c.get("template"), c.get("insight")) for c in self.learning.changes()}
            in_use = self.ws.templates_in_use()
            for tpl in self.store.list():
                if "error" in tpl or not tpl.get("adaptive") or in_use.get(tpl["name"]):
                    continue
                for ins in certain:
                    if (tpl["name"], ins["id"]) in done:
                        continue
                    fix = changes_for(ins, tpl["values"])
                    if fix:
                        try:
                            result = self.apply(tpl["name"], fix, ins["title"], "automatic", ins["id"])
                        except ServiceError:
                            continue
                        tpl = result["template"]
                        applied.append(result["change"])
        return applied

    def revert(self, change_id: str) -> dict:
        change = next((c for c in self.learning.changes() if c["id"] == change_id), None)
        if change is None:
            raise ServiceError("change not found", 404)
        if change.get("reverted"):
            raise ServiceError("this change was already reverted", 409)
        tpl = self._wrap(self.store.read, change["template"])
        current = flatten(tpl.get("values", {}))
        restore = {k: v for k, v in change["before"].items() if current.get(k) == change["after"].get(k)}
        if restore:
            self._wrap(self.store.set_values, change["template"], restore)
        self.learning.mark_reverted(change_id)
        return {"reverted": change_id, "restored": restore, "template": self.get(change["template"])}

    def learning_state(self) -> dict:
        knowledge = self.knowledge()
        adapted = self.auto_adapt(knowledge)
        return _jsonable({**knowledge, "settings": self.learning.settings(),
                          "changes": self.learning.changes()[::-1], "adapted_now": adapted})

    def set_settings(self, auto_adapt: bool) -> dict:
        return self.learning.set_settings(auto_adapt=bool(auto_adapt))


# ===================================================================== training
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

    def start(self, config: str | None, run_name: str, resume: bool, overrides: list[str]) -> dict:
        run = self.ws.run_dir(run_name)
        with self._lock:
            status = self.ws.run_status(run) if run.exists() else {}
            if status.get("state") in ("running", "active") or self._launched_alive(run_name):
                raise ServiceError(f"run {run_name!r} is already running", 409)
            if (run / "checkpoints" / "latest.pt").exists() and not resume:
                raise ServiceError(f"run {run_name!r} already exists: enable 'resume' or choose another name", 409)
            if resume and not (run / "checkpoints" / "latest.pt").exists():
                raise ServiceError(f"run {run_name!r} has no checkpoint to resume from", 409)
            items = [s.strip() for s in [f"run_name={run_name}", f"runs_dir={self.ws.runs_dir.as_posix()}",
                                         *overrides] if s.strip()]
            for item in items:
                if "=" not in item:
                    raise ServiceError(f"override must look like section.key=value: {item!r}")
            # A resumed run continues from its own stored configuration (overrides on top), not from
            # whichever template happens to be selected: hidden settings such as the network shape
            # must match the checkpoint.
            base = run / "config.json" if resume and (run / "config.json").exists() else (
                self.ws.resolve(config) if config else None)
            try:  # validate here so that mistakes are reported at once instead of in a log file
                cfg = load_config(base, items)
            except Exception as exc:
                raise ServiceError(f"invalid configuration: {exc}") from exc
            cmd = [sys.executable, "-m", "hexzero", "train"]
            if base is not None:
                cmd += ["--config", str(base)]
            for item in items:
                cmd += ["--set", item]
            if resume:
                cmd.append("--resume")
            run.mkdir(parents=True, exist_ok=True)
            (run / STOP_FILE).unlink(missing_ok=True)
            if not resume:  # lets the GUI list and monitor the run from the first second
                write_json_atomic(run / "config.json", cfg.to_dict())
                if base is not None and base.suffix == ".toml" and base.parent.name in ("templates", "configs"):
                    write_json_atomic(run / TEMPLATE_FILE, {"template": base.stem, "created": time.time()})
                else:
                    (run / TEMPLATE_FILE).unlink(missing_ok=True)
            console = open(run / "console.log", "a", encoding="utf-8")
            console.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
            console.flush()
            kwargs: dict[str, Any] = {}
            if sys.platform == "win32":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                kwargs["start_new_session"] = True  # own process group: kill reaches every worker
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            package_root = str(Path(__file__).resolve().parents[2])  # works with --root elsewhere too
            env["PYTHONPATH"] = os.pathsep.join(p for p in (package_root, env.get("PYTHONPATH")) if p)
            try:
                proc = subprocess.Popen(cmd, cwd=self.ws.root, stdout=console, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, env=env, **kwargs)
            finally:
                console.close()
            # Until the pipeline writes its own status (after importing torch etc.) the run is "launching".
            metrics = _read_jsonl(run / "metrics.jsonl") if resume else []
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
        status = _read_json(run / STATUS_FILE, {}) or {}
        if status.get("pid") == entry.process.pid and status.get("state") == "running":
            errors = _console_errors(run / "console.log")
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
        run = self.ws.run_dir(run_name)
        while True:
            time.sleep(1.0)
            if run_name not in self.pending_device:
                return  # cancelled (killed)
            status = self.ws.run_status(run)
            if status.get("state") == "running":
                continue
            launched = self.procs.get(run_name)
            if launched is not None and launched.process.poll() is None:
                continue  # the status says stopped, but the process is still shutting down
            with self._lock:
                device = self.pending_device.pop(run_name, None)
            if device is None:
                return
            if status.get("state") != "stopped":
                return  # finished or failed: nothing to continue
            try:
                self.start(None, run_name, True, [f"device={device}"])
            except ServiceError as exc:
                status = _read_json(run / STATUS_FILE, {}) or {}
                status["error"] = f"could not restart on {device}: {exc}"
                write_json_atomic(run / STATUS_FILE, status)
            return

    def stop(self, run_name: str, force: bool = False) -> dict:
        run = self.ws.run_dir(run_name)
        with self._lock:  # an explicit stop or kill cancels a pending device switch
            self.pending_device.pop(run_name, None)
        status = _read_json(run / STATUS_FILE, {}) or {}
        if not force:
            if status.get("state") != "running" or not _pid_alive(status):
                raise ServiceError("this run is not running", 409)
            (run / STOP_FILE).touch()
            return {"run": run_name, "stopping": "after the current iteration"}
        if psutil is None:
            raise ServiceError("kill needs the 'psutil' package (pip install psutil)", 500)
        proc = _training_process(status) if status.get("state") == "running" else None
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
            _kill_tree(proc)
            if launched is not None and launched.process.pid == proc.pid:
                try:
                    launched.process.wait(timeout=5)  # reap: no zombie, no stale "running"
                except subprocess.TimeoutExpired:
                    pass
        (run / STOP_FILE).unlink(missing_ok=True)
        status = _read_json(run / STATUS_FILE, {}) or {}  # re-read: the process may have written it
        if status:
            status.update({"state": "stopped", "phase": "", "updated": time.time(), "killed": True})
            write_json_atomic(run / STATUS_FILE, status)
        return {"run": run_name, "killed": killed}

    def processes(self) -> list[dict]:
        out = []
        for name, p in list(self.procs.items()):
            code = p.process.poll()
            out.append({"run": name, "pid": p.process.pid, "started": p.started,
                        "running": code is None, "exit_code": code})
        return out


def _kill_tree(proc) -> None:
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


# ===================================================================== analysis
class ModelCache:
    """Loads networks on demand on ``device`` (CPU by default: lowest latency for the single-position
    searches of play and analysis; a GPU pays off for large networks)."""

    def __init__(self, ws: Workspace, capacity: int = 6, device: str = "cpu"):
        self.ws = ws
        self.device = device
        self.capacity = capacity
        self._models: OrderedDict[str, tuple[float, NeuralEvaluator, Any, threading.Lock]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, rel: str) -> tuple[NeuralEvaluator, Any, threading.Lock]:
        path = self.ws.resolve(rel)
        if not path.exists():
            raise ServiceError(f"checkpoint {rel!r} not found", 404)
        mtime = path.stat().st_mtime
        with self._lock:
            hit = self._models.get(rel)
            if hit is not None and hit[0] == mtime:
                self._models.move_to_end(rel)
                return hit[1], hit[2], hit[3]
        ckpt = load_checkpoint(path, "cpu")
        model = HexNet(ModelConfig(**ckpt["model_config"]))
        model.load_state_dict(ckpt["model"])
        model.to(self.device).eval()
        cfg = config_from_dict(ckpt["config"])
        entry = (mtime, NeuralEvaluator(model, self.device, 100_000), cfg, threading.Lock())
        with self._lock:
            self._models[rel] = entry
            while len(self._models) > self.capacity:
                self._models.popitem(last=False)
        return entry[1], entry[2], entry[3]

    def set_device(self, device: str) -> None:
        with self._lock:
            self.device = device
            self._models.clear()


def replay(size: int, moves: list[int]) -> HexState:
    state = HexState(size)
    for m in moves:
        try:
            state.play(int(m))
        except ValueError as exc:
            raise ServiceError(str(exc)) from exc
    return state


class Analyzer:
    def __init__(self, ws: Workspace):
        self.ws = ws
        self.models = ModelCache(ws)
        self._rollout_lock = threading.Lock()

    @property
    def device(self) -> str:
        return self.models.device

    def set_device(self, device: str) -> dict:
        """Device for play, analysis and arena jobs started from now on."""
        self.models.set_device(check_device(device, allow_auto=False))
        return {"device": self.device}

    def board_size_of(self, player: str) -> int | None:
        if player in (RANDOM, ROLLOUT):
            return None
        return self.ws.checkpoint_info(self.ws.resolve(player)).get("board_size")

    def analyse(self, player: str, size: int, moves: list[int], simulations: int,
                seed: int | None = None, board: list[int] | None = None, to_play: int | None = None) -> dict:
        """Search a position given by ``moves`` (or by ``board`` + ``to_play``).
        ``simulations == 0`` returns the raw network output only."""
        if board is not None:
            if len(board) != size * size or any(v not in (-1, 0, 1) for v in board):
                raise ServiceError("board must contain size*size values from {-1, 0, 1}")
            if to_play not in (None, 1, -1):
                raise ServiceError("to_play must be 1 or -1")
            state = HexState.from_board(np.asarray(board).reshape(size, size), to_play)
        else:
            state = replay(size, moves)
        n2 = size * size
        result: dict[str, Any] = {"to_play": state.to_play, "winner": state.winner,
                                  "num_moves": state.num_moves}
        if state.is_terminal():
            return result
        rng = np.random.default_rng(seed)
        legal = state.legal_actions()
        if player == RANDOM:
            result.update({"best": int(rng.choice(legal)), "value": None})
            return result
        if player == ROLLOUT:
            evaluator, mcts_cfg, lock = RolloutEvaluator(1, seed), MCTSConfig(), self._rollout_lock
            simulations = max(simulations, 1)
        else:
            evaluator, cfg, lock = self.models.get(player)
            if cfg.game.board_size != size:
                raise ServiceError(f"this network was trained on {cfg.game.board_size}x{cfg.game.board_size}; "
                                   f"the board is {size}x{size}")
            mcts_cfg = cfg.mcts
        mcts_cfg = MCTSConfig(**{**vars(mcts_cfg), "dirichlet_epsilon": 0.0, "reuse_tree": False})
        t0 = time.perf_counter()
        with lock:
            priors, values = evaluator.evaluate([state])
            result["prior"] = [float(x) for x in priors[0]]
            result["net_value"] = float(values[0])
            if simulations <= 0:
                result["best"] = int(np.argmax(priors[0]))
                result["value"] = float(values[0])
                return result
            tree = MCTS(mcts_cfg, rng)
            tree.set_root(state)
            tree.search(evaluator, simulations)
        root = tree.root
        visits = np.zeros(n2)
        q = np.full(n2, np.nan)
        visits[root.actions] = root.N
        with np.errstate(invalid="ignore", divide="ignore"):
            q[root.actions] = np.where(root.N > 0, root.W / np.maximum(root.N, 1e-9), np.nan)
        total = max(root.N.sum(), 1.0)
        order = np.argsort(-root.N)[:8]
        result.update({
            "best": tree.select_action(0.0),
            "value": tree.root_value(),
            "visits": [float(v / total) for v in visits],
            "q": [None if math.isnan(x) else float(x) for x in q],
            "top": [{"move": int(root.actions[i]), "share": float(root.N[i] / total),
                     "prior": float(root.raw_priors[i]),
                     "q": float(root.W[i] / root.N[i]) if root.N[i] > 0 else None} for i in order],
            "pv": tree.principal_variation(12),
            "simulations": int(total),
            "seconds": time.perf_counter() - t0,
        })
        return result

    def player(self, spec: str, simulations: int, size: int) -> tuple[Player, MCTSConfig | None]:
        if spec == RANDOM:
            return Player(RANDOM, None, 0), None
        if spec == ROLLOUT:
            return Player(ROLLOUT, RolloutEvaluator(1), simulations), None
        path = self.ws.resolve(spec)
        if not path.exists():
            raise ServiceError(f"checkpoint {spec!r} not found", 404)
        # a private evaluator per job: matches run in their own thread
        ckpt = load_checkpoint(path, "cpu")
        model = HexNet(ModelConfig(**ckpt["model_config"]))
        model.load_state_dict(ckpt["model"])
        device = self.device
        model.to(device).eval()
        cfg = config_from_dict(ckpt["config"])
        if cfg.game.board_size != size:
            raise ServiceError(f"{spec} was trained on {cfg.game.board_size}x{cfg.game.board_size}, "
                               f"the match is {size}x{size}")
        return Player(spec, NeuralEvaluator(model, device, 100_000), simulations), cfg.mcts


# ======================================================================== jobs
def fit_elo(names: list[str], results: dict[tuple[int, int], tuple[int, int]], iters: int = 500) -> list[float]:
    """Bradley-Terry ratings (Elo scale, mean 0) via the MM algorithm (Hunter 2004).

    Every pairing gets half a virtual win and loss, which keeps 100 % scores finite.
    """
    k = len(names)
    wins = np.zeros((k, k))
    for (i, j), (w, l) in results.items():
        if w + l > 0:
            wins[i, j] += w + 0.5
            wins[j, i] += l + 0.5
    games = wins + wins.T
    if games.sum() == 0:
        return [0.0] * k
    gamma = np.ones(k)
    total_wins = wins.sum(axis=1)
    for _ in range(iters):
        denom = (games / (gamma[:, None] + gamma[None, :])).sum(axis=1)
        new = np.where(denom > 0, total_wins / np.maximum(denom, 1e-12), gamma)
        new /= np.exp(np.mean(np.log(np.maximum(new, 1e-12))))
        if np.max(np.abs(new - gamma)) < 1e-10:
            gamma = new
            break
        gamma = new
    elo = 400.0 * np.log10(np.maximum(gamma, 1e-12))
    return [float(x) for x in elo - elo.mean()]


@dataclass
class Job:
    id: str
    kind: str
    params: dict
    state: str = "running"   # running | finished | stopped | error
    progress: float = 0.0
    message: str = ""
    result: dict = field(default_factory=dict)
    started: float = field(default_factory=time.time)
    finished: float | None = None
    stop_event: threading.Event = field(default_factory=threading.Event)

    def public(self) -> dict:
        return _jsonable({"id": self.id, "kind": self.kind, "params": self.params, "state": self.state,
                          "progress": self.progress, "message": self.message, "result": self.result,
                          "started": self.started, "finished": self.finished})


class JobManager:
    """Background matches and tournaments (one thread per job)."""

    def __init__(self, ws: Workspace, analyzer: Analyzer):
        self.ws = ws
        self.analyzer = analyzer
        self.jobs: OrderedDict[str, Job] = OrderedDict()

    def list(self) -> list[dict]:
        return [j.public() for j in reversed(self.jobs.values())]

    def get(self, job_id: str) -> dict:
        if job_id not in self.jobs:
            raise ServiceError("job not found", 404)
        return self.jobs[job_id].public()

    def stop(self, job_id: str) -> dict:
        if job_id not in self.jobs:
            raise ServiceError("job not found", 404)
        self.jobs[job_id].stop_event.set()
        return self.jobs[job_id].public()

    def _launch(self, kind: str, params: dict, target) -> dict:
        job = Job(uuid.uuid4().hex[:8], kind, params)
        self.jobs[job.id] = job
        while len(self.jobs) > 50:
            self.jobs.popitem(last=False)

        def runner():
            try:
                target(job)
                job.state = "stopped" if job.stop_event.is_set() else "finished"
            except Exception as exc:
                job.state = "error"
                job.message = f"{type(exc).__name__}: {exc}"
            job.finished = time.time()
            job.progress = 1.0 if job.state == "finished" else job.progress

        threading.Thread(target=runner, daemon=True, name=f"job-{job.id}").start()
        return job.public()

    @staticmethod
    def _label(spec: str) -> str:
        if spec in (RANDOM, ROLLOUT):
            return spec
        p = Path(spec)
        return f"{p.parent.parent.name}/{p.stem}" if p.parent.name == "checkpoints" else p.stem

    def start_match(self, a: str, b: str, games: int, sims_a: int, sims_b: int, size: int,
                    opening_moves: int, seed: int) -> dict:
        pa, cfg_a = self.analyzer.player(a, sims_a, size)
        pb, cfg_b = self.analyzer.player(b, sims_b, size)
        mcts_cfg = cfg_a or cfg_b or MCTSConfig()
        la, lb = self._label(a), self._label(b)
        params = {"a": a, "b": b, "label_a": la, "label_b": lb, "games": games, "sims_a": sims_a,
                  "sims_b": sims_b, "size": size, "opening_moves": opening_moves}

        def target(job: Job):
            total = 2 * ((games + 1) // 2)

            def on_progress(res: MatchResult, _total: int):
                job.progress = res.games / total
                job.result = self._match_summary(res)

            res = play_match(pa, pb, mcts_cfg, size, games, opening_moves, seed=seed,
                             max_concurrent=16, progress=on_progress, should_stop=job.stop_event.is_set)
            job.result = self._match_summary(res)
            records = [{"moves": r["moves"], "winner": r["winner"], "opening": r["opening"],
                        "players": [la, lb] if r["a_colour"] == 1 else [lb, la]} for r in res.records]
            if records:
                job.result["file"] = self.ws.save_games("match", f"{la} vs {lb}", size, records,
                                                        {"summary": job.result})

        return self._launch("match", params, target)

    @staticmethod
    def _match_summary(res: MatchResult) -> dict:
        lo, hi = res.elo_ci95()
        return {"wins": res.wins, "losses": res.losses, "games": res.games, "score": res.score,
                "elo": res.elo, "elo_low": lo, "elo_high": hi, "wins_as_first": res.wins_as_first,
                "games_as_first": res.games_as_first}

    def start_tournament(self, players: list[str], games_per_pair: int, sims: int, size: int,
                         opening_moves: int, seed: int) -> dict:
        if len(players) < 2:
            raise ServiceError("a tournament needs at least two players")
        built = [self.analyzer.player(p, sims, size) for p in players]
        labels = [self._label(p) for p in players]
        mcts_cfg = next((c for _, c in built if c is not None), MCTSConfig())
        params = {"players": players, "labels": labels, "games_per_pair": games_per_pair, "sims": sims,
                  "size": size, "opening_moves": opening_moves}

        def target(job: Job):
            pairs = [(i, j) for i in range(len(players)) for j in range(i + 1, len(players))]
            results: dict[tuple[int, int], tuple[int, int]] = {}
            records = []
            for n, (i, j) in enumerate(pairs):
                if job.stop_event.is_set():
                    break
                job.message = f"{labels[i]} vs {labels[j]}"
                res = play_match(built[i][0], built[j][0], mcts_cfg, size, games_per_pair, opening_moves,
                                 seed=seed + n, max_concurrent=16, should_stop=job.stop_event.is_set)
                results[(i, j)] = (res.wins, res.losses)
                for r in res.records:
                    records.append({"moves": r["moves"], "winner": r["winner"], "opening": r["opening"],
                                    "players": [labels[i], labels[j]] if r["a_colour"] == 1
                                    else [labels[j], labels[i]]})
                elo = fit_elo(labels, results)
                job.progress = (n + 1) / len(pairs)
                job.result = {
                    "ratings": sorted(({"player": labels[k], "elo": elo[k]} for k in range(len(labels))),
                                      key=lambda x: -x["elo"]),
                    "pairs": [{"a": labels[a], "b": labels[b], "wins": w, "losses": l}
                              for (a, b), (w, l) in results.items()],
                }
            job.message = ""
            if records:
                job.result["file"] = self.ws.save_games("tournament", "Tournament: " + ", ".join(labels), size,
                                                        records, {"summary": job.result})

        return self._launch("tournament", params, target)


# ===================================================================== analysis
def opening_statistics(ws: Workspace, run_name: str, last_iterations: int = 0) -> dict:
    """First-move frequencies and win rates from the stored self-play games of a run."""
    run = ws.run_dir(run_name)
    files = sorted((run / "games").glob("selfplay_iter_*.json"))
    if last_iterations > 0:
        files = files[-last_iterations:]
    size = None
    counts = wins = None
    lengths_by_iter = []
    total = first_wins = 0
    for f in files:
        data = _read_json(f, {}) or {}
        size = size or data.get("board_size")
        if size is None:
            continue
        if counts is None:
            counts, wins = np.zeros(size * size), np.zeros(size * size)
        games = data.get("games", [])
        if games:
            lengths_by_iter.append({"iteration": data.get("iteration"),
                                    "mean": float(np.mean([len(g["moves"]) for g in games]))})
        for g in games:
            if not g["moves"]:
                continue
            first = g["moves"][0]
            counts[first] += 1
            wins[first] += g["winner"] == 1
            total += 1
            first_wins += g["winner"] == 1
    if counts is None:
        return {"board_size": None, "games": 0}
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(counts > 0, wins / np.maximum(counts, 1), np.nan)
    return _jsonable({"board_size": size, "games": total, "files": len(files),
                      "first_move_share": [float(c / max(total, 1)) for c in counts],
                      "first_move_winrate": [None if math.isnan(x) else float(x) for x in rate],
                      "first_player_winrate": first_wins / max(total, 1),
                      "lengths": lengths_by_iter})
