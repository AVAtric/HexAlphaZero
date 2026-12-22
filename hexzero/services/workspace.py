"""File-system view of a project: runs, checkpoints, stored games and opening statistics."""
from __future__ import annotations

import math
import shutil
import time
import uuid
from pathlib import Path

import numpy as np

from ..games import game_of, get_game
from ..pipeline import STATUS_FILE, STOP_FILE, TEMPLATE_FILE, write_json_atomic
from ..utils import load_checkpoint
from .common import ServiceError, console_errors, jsonable, pid_alive, read_json, read_jsonl, tail_lines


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
            origin = read_json(run / TEMPLATE_FILE, {}) or {}
            if origin.get("template") and (run / STATUS_FILE).exists():
                if self.run_status(run).get("state") in ("running", "active"):
                    out.setdefault(origin["template"], []).append(run.name)
        return out

    # ------------------------------------------------------------------ runs
    def run_status(self, run: Path) -> dict:
        status = read_json(run / STATUS_FILE, {}) or {}
        state = status.get("state", "unknown")
        if state == "running" and not pid_alive(status):
            if status.get("phase") == "launching":
                state = "error"
                status.setdefault("error", "the training process exited during start-up (see the log)")
            else:
                state = "interrupted"  # crashed, killed outside the GUI, or the machine restarted
            status["phase"] = ""
        if state == "unknown":  # run created before status files existed
            metrics = read_jsonl(run / "metrics.jsonl")
            cfg = read_json(run / "config.json", {}) or {}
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
            cfg = read_json(run / "config.json", {}) or {}
            metrics = read_jsonl(run / "metrics.jsonl")
            last = metrics[-1] if metrics else {}
            evals = [m for m in metrics if "eval/vs_best_score" in m]
            out.append(jsonable({
                "name": run.name,
                "game": game_of(cfg),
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
        return jsonable({
            "name": name,
            "config": read_json(run / "config.json", {}),
            "status": self.run_status(run),
            "metrics": read_jsonl(run / "metrics.jsonl"),
            "checkpoints": [self.checkpoint_info(p) for p in sorted((run / "checkpoints").glob("*.pt"))],
            "games": self.game_files(run / "games"),
        })

    # ---------------------------------------------------------------- disk space
    def _require_stopped(self, run: Path, action: str) -> None:
        if not (run / "config.json").exists():
            raise ServiceError(f"run {run.name!r} not found", 404)
        if self.run_status(run).get("state") in ("running", "active"):
            raise ServiceError(f"{run.name!r} is training: stop it before you {action}", 409)

    @staticmethod
    def _size(path: Path) -> int:
        if path.is_file():
            return path.stat().st_size
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else 0

    def disk_usage(self, name: str) -> dict:
        """Bytes a run takes on disk, and how many of them ``clean_run`` would free."""
        run = self.run_dir(name)
        snapshots = self._removable_snapshots(run)
        games = self._removable_games(run)
        buffer = run / "replay_buffer.npz"
        parts = {"checkpoints": self._size(run / "checkpoints"), "replay buffer": self._size(buffer),
                 "games": self._size(run / "games")}
        total = self._size(run)
        parts["other"] = max(0, total - sum(parts.values()))
        freeable = sum(p.stat().st_size for p in snapshots + games) + (buffer.stat().st_size if buffer.exists() else 0)
        return {"total": total, "parts": parts, "freeable": freeable}

    def _removable_snapshots(self, run: Path) -> list[Path]:
        """iter_* checkpoints except the milestones (best.pt and latest.pt always stay)."""
        cfg = read_json(run / "config.json", {}) or {}
        every = (cfg.get("train") or {}).get("checkpoint_milestone_every", 10) or 0
        out = []
        for p in sorted((run / "checkpoints").glob("iter_*.pt")):
            try:
                it = int(p.stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            if not (every > 0 and (it + 1) % every == 0):
                out.append(p)
        return out

    @staticmethod
    def _removable_games(run: Path, keep: int = 10) -> list[Path]:
        """Stored self-play and evaluation games except those of the last ``keep`` iterations."""
        out = []
        for prefix in ("selfplay_iter_", "eval_iter_"):
            files = sorted((run / "games").glob(f"{prefix}*.json"))
            out += files[:-keep] if len(files) > keep else []
        return out

    def clean_run(self, name: str) -> dict:
        """Free disk space of a run that is not training: the replay buffer (a resumed run refills it
        with new games), old iteration checkpoints except milestones, and stored games except those of
        the last 10 iterations. best.pt, latest.pt, metrics and logs stay, so nothing is lost for
        playing, analysing or resuming."""
        run = self.run_dir(name)
        self._require_stopped(run, "free its disk space")
        freed, files = 0, self._removable_snapshots(run) + self._removable_games(run)
        buffer = run / "replay_buffer.npz"
        if buffer.exists():
            files.append(buffer)
        for p in files:
            try:
                size = p.stat().st_size
                p.unlink()
                freed += size
            except OSError:
                pass
        return {"run": name, "freed": freed, "files": len(files)}

    def delete_run(self, name: str) -> dict:
        """Delete a run that is not training, with its networks, games and logs."""
        run = self.run_dir(name)
        self._require_stopped(run, "delete it")
        size = self._size(run)
        try:
            shutil.rmtree(run)
        except OSError as exc:  # e.g. Windows: a file is still open in another program
            raise ServiceError(f"could not delete everything in {run}: {exc}", 500) from exc
        self._ckpt_meta = {k: v for k, v in self._ckpt_meta.items() if not k.startswith(str(run))}
        return {"run": name, "freed": size}

    def run_log(self, name: str, lines: int = 200) -> list[str]:
        run = self.run_dir(name)
        log = tail_lines(run / "train.log", lines)
        errors = console_errors(run / "console.log")
        return log + (["", "--- error output of the last launch (console.log) ---", *errors] if errors else [])

    # ----------------------------------------------------------- checkpoints
    def checkpoint_info(self, path: Path) -> dict:
        key = str(path)
        mtime = path.stat().st_mtime
        cached = self._ckpt_meta.get(key)
        if cached is None or cached[0] != mtime:
            try:
                ckpt = load_checkpoint(path, "cpu")
                meta = {"iteration": ckpt.get("iteration"), "game": game_of(ckpt.get("config")),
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
            data = read_json(p, {}) or {}
            games = data.get("games", [])
            out.append({"path": self.rel(p), "name": p.stem, "kind": data.get("kind", "?"),
                        "game": data.get("game") or "hex",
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
        return read_json(path, {}) or {}

    def save_games(self, kind: str, title: str, board_size: int, games: list[dict], extra: dict | None = None,
                   game: str = "hex") -> str:
        self.saved_games_dir.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = self.saved_games_dir / f"{kind}_{stamp}_{uuid.uuid4().hex[:4]}.json"
        write_json_atomic(path, {"kind": kind, "title": title, "game": game, "board_size": board_size,
                                 "created": time.time(), "games": games, **(extra or {})})
        return self.rel(path)



def opening_statistics(ws: Workspace, run_name: str, last_iterations: int = 0) -> dict:
    """First-move frequencies and win rates from the stored self-play games of a run (per action of the
    game: the cell in Hex, the move in Checkers). A draw counts half a win."""
    run = ws.run_dir(run_name)
    game = get_game(game_of(read_json(run / "config.json", {})))
    files = sorted((run / "games").glob("selfplay_iter_*.json"))
    if last_iterations > 0:
        files = files[-last_iterations:]
    size = None
    counts = wins = None
    lengths_by_iter = []
    total = first_wins = 0
    for f in files:
        data = read_json(f, {}) or {}
        size = size or data.get("board_size")
        if size is None:
            continue
        if counts is None:
            counts, wins = np.zeros(game.num_actions(size)), np.zeros(game.num_actions(size))
        games = data.get("games", [])
        if games:
            lengths_by_iter.append({"iteration": data.get("iteration"),
                                    "mean": float(np.mean([len(g["moves"]) for g in games]))})
        for g in games:
            if not g["moves"]:
                continue
            first = g["moves"][0]
            counts[first] += 1
            wins[first] += 1.0 if g["winner"] == 1 else 0.5 if g["winner"] == 0 else 0.0
            total += 1
            first_wins += g["winner"] == 1
    if counts is None:
        return {"board_size": None, "games": 0, "game": game.name}
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(counts > 0, wins / np.maximum(counts, 1), np.nan)
    return jsonable({"board_size": size, "game": game.name, "games": total, "files": len(files),
                      "first_move_share": [float(c / max(total, 1)) for c in counts],
                      "first_move_winrate": [None if math.isnan(x) else float(x) for x in rate],
                      "first_player_winrate": first_wins / max(total, 1),
                      "lengths": lengths_by_iter})
