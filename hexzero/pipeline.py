"""The AlphaZero training loop: self-play -> replay buffer -> optimisation -> evaluation."""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import platform
import shutil
import signal
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .arena import Player, play_match
from .config import Config
from .evaluator import NeuralEvaluator, RolloutEvaluator
from .games import game_of, get_game
from .network import HexNet, count_parameters
from .replay_buffer import ReplayBuffer
from .selfplay import SelfPlayEngine
from .trainer import NonFiniteLoss, Trainer
from .utils import MetricsWriter, close_file_logging, load_checkpoint, resolve_device, save_checkpoint, seed_everything, setup_logging
from .fileio import replace_file

log = logging.getLogger("hexzero")

STOP_FILE = "STOP"          # create this file in the run directory to stop after the current iteration
STATUS_FILE = "status.json"
TEMPLATE_FILE = "template.json"  # which template a run was started from (for the learning engine and the GUI)
EVAL_CACHE = 50_000         # network answers cached per evaluation match
MAX_RECOVERIES = 3          # automatic learning-rate reductions after a diverged loss before giving up


def machine_id() -> str:
    """Coarse hardware fingerprint, so speed measurements from different computers are not mixed."""
    return f"{platform.system()}-{platform.machine()}-{os.cpu_count() or 0}cpu"


ENVIRONMENT_FILE = "environment.json"


def source_commit() -> str | None:
    """Git commit of the source when HexAlphaZero runs from a checkout (``None`` in an installed or
    bundled copy). Reads ``.git`` directly: no git program needed."""
    git = Path(__file__).resolve().parent.parent / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        if (git / ref).is_file():
            return (git / ref).read_text().strip()
        for line in (git / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return None


def environment(device) -> dict:
    """What produced a run's results: software versions, source commit, device and machine."""
    from . import __version__
    return {"started": time.time(), "hexalphazero": __version__, "source_commit": source_commit(),
            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "device": str(device), "cuda": torch.version.cuda if torch.cuda.is_available() else None,
            "platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "cpus": os.cpu_count(), "machine": machine_id()}


def record_environment(run_dir: Path, device, start_iteration: int) -> None:
    """Append this session (a start or a resume) to ``environment.json`` of the run."""
    path = run_dir / ENVIRONMENT_FILE
    try:
        sessions = json.loads(path.read_text(encoding="utf-8")).get("sessions", [])
    except (OSError, ValueError, AttributeError):
        sessions = []
    sessions.append({**environment(device), "start_iteration": start_iteration})
    write_json_atomic(path, {"sessions": sessions})


def write_json_atomic(path: Path, data) -> None:
    # A per-process temp name: the GUI and the training process may both write status.json.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    replace_file(tmp, path)


class AlphaZeroPipeline:
    def __init__(self, cfg: Config, resume: bool = False, template: str | None = None):
        self.cfg = cfg
        self.recoveries = 0
        self.run_dir = cfg.run_dir
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        setup_logging(self.run_dir / "train.log")
        seed_everything(cfg.seed)
        if cfg.torch_threads > 0:
            torch.set_num_threads(cfg.torch_threads)
        self.device = resolve_device(cfg.device)
        self.rng = np.random.default_rng(cfg.seed)

        self.model = HexNet(cfg.model).to(self.device)
        self.best_model = copy.deepcopy(self.model).eval()
        self.game = get_game(cfg.game.name)
        n = cfg.game.board_size
        self.buffer = ReplayBuffer(cfg.train.replay_capacity, n, self.game.planes, self.game.num_actions(n),
                                   self.game.symmetry)
        steps_hint = cfg.train.iterations * self._expected_steps_per_iteration()
        self.trainer = Trainer(self.model, cfg.train, self.device, steps_hint, cfg.game.name)
        self.start_iteration = 0
        self.best_iteration = 0

        latest = self.ckpt_dir / "latest.pt"
        if resume and latest.exists():
            self._resume(latest)
        elif resume:
            log.warning("no checkpoint in %s: starting a new run", self.ckpt_dir)
        elif (self.ckpt_dir / "latest.pt").exists():
            raise FileExistsError(f"{self.run_dir} already contains a run; pass --resume or choose another run_name")

        self._write_config()
        if template and not (resume and (self.run_dir / TEMPLATE_FILE).exists()):
            write_json_atomic(self.run_dir / TEMPLATE_FILE, {"template": template, "created": time.time()})
        record_environment(self.run_dir, self.device, self.start_iteration)
        self.metrics = MetricsWriter(self.run_dir, cfg.tensorboard)
        self.selfplay = SelfPlayEngine(cfg, self.device)
        log.info("game=%s device=%s parameters=%s board=%dx%d run_dir=%s", self.game.name, self.device,
                 f"{count_parameters(self.model):,}", cfg.game.board_size, cfg.game.board_size, self.run_dir)

    # ------------------------------------------------------------ helpers
    def _write_config(self) -> None:
        with open(self.run_dir / "config.json", "w", encoding="utf-8") as fh:
            json.dump(self.cfg.to_dict(), fh, indent=2)

    def _recover_from_divergence(self, it: int, exc: Exception) -> None:
        """Self-healing: restore the last good weights and halve the learning rate. The new rate is
        stored in config.json, so a resumed run keeps it, and the learning engine learns from it."""
        self.recoveries += 1
        if self.recoveries > MAX_RECOVERIES:
            raise RuntimeError(f"training diverged {self.recoveries} times ({exc}); lower train.lr") from exc
        t = self.cfg.train
        old = t.lr
        t.lr = old / 2
        t.min_lr = min(t.min_lr, t.lr)
        latest = self.ckpt_dir / "latest.pt"
        source = latest if latest.exists() else self.ckpt_dir / "best.pt"
        ckpt = load_checkpoint(source, self.device)
        self.model.load_state_dict(ckpt["model"])
        if "trainer" in ckpt:
            self.trainer.load_state_dict(ckpt["trainer"])
        else:  # no optimiser state yet: start a fresh one with the new rate
            self.trainer = Trainer(self.model, t, self.device, self.trainer.total_steps_hint, self.cfg.game.name)
        self._write_config()
        log.warning("iter %d | %s: restored %s and lowered the learning rate %.2e -> %.2e "
                    "(automatic recovery %d/%d)", it, exc, source.name, old, t.lr, self.recoveries,
                    MAX_RECOVERIES)
    def _expected_steps_per_iteration(self) -> int:
        t, sp, mc = self.cfg.train, self.cfg.selfplay, self.cfg.mcts
        if t.steps_per_iteration > 0:
            return t.steps_per_iteration
        n2 = self.cfg.game.board_size ** 2
        est_samples = sp.games_per_iteration * (self.game.planning.schedule_ratio * n2) * mc.full_search_prob
        return max(1, math.ceil(est_samples * t.sample_reuse / t.batch_size))

    def _resume(self, path: Path) -> None:
        ckpt = load_checkpoint(path, self.device)
        saved_size = ckpt.get("config", {}).get("game", {}).get("board_size", self.cfg.game.board_size)
        saved_game = game_of(ckpt.get("config"))
        saved_model = ckpt.get("model_config") or {}
        wanted = vars(self.cfg.model)
        if (any(wanted.get(k) != v for k, v in saved_model.items()) or saved_size != self.cfg.game.board_size
                or saved_game != self.game.name):
            raise ValueError(
                f"cannot resume {self.run_dir}: the checkpoint has {saved_game} board {saved_size} and network "
                f"{saved_model}, the config asks for {self.game.name} board {self.cfg.game.board_size} and "
                f"network {wanted}. Resume with the run's own settings "
                f"(omit --config to use {self.run_dir / 'config.json'}).")
        self.model.load_state_dict(ckpt["model"])
        self.trainer.load_state_dict(ckpt["trainer"])
        self.start_iteration = int(ckpt["iteration"]) + 1
        self.best_iteration = int(ckpt.get("best_iteration", 0))
        best_path = self.ckpt_dir / "best.pt"
        if best_path.exists():
            self.best_model.load_state_dict(load_checkpoint(best_path, self.device)["model"])
        else:
            self.best_model.load_state_dict(self.model.state_dict())
        buffer_path = self.run_dir / "replay_buffer.npz"
        if buffer_path.exists():
            self.buffer.load(buffer_path)
        log.info("resumed from %s (next iteration %d, %d samples in buffer)", path, self.start_iteration,
                 len(self.buffer))

    def _save(self, iteration: int) -> None:
        extra = {"trainer": self.trainer.state_dict(), "best_iteration": self.best_iteration}
        save_checkpoint(self.ckpt_dir / "latest.pt", self.model, self.cfg, iteration, extra)
        shutil.copyfile(self.ckpt_dir / "latest.pt", self.ckpt_dir / f"iter_{iteration:04d}.pt")
        milestone = self.cfg.train.checkpoint_milestone_every
        snapshots = [p for p in sorted(self.ckpt_dir.glob("iter_*.pt"))
                     if not (milestone > 0 and (int(p.stem.split("_")[1]) + 1) % milestone == 0)]
        for old in snapshots[: max(0, len(snapshots) - self.cfg.train.checkpoint_keep)]:
            old.unlink()
        # The replay buffer is compressed in the background (zlib releases the GIL): about a second per
        # iteration less on the critical path. A snapshot is taken now, so the next iteration may change
        # the buffer while it is written; the previous write is always finished first.
        self._wait_for_buffer_save()
        snapshot = self.buffer.snapshot()
        self._buffer_saver = threading.Thread(target=self._write_buffer, args=(snapshot,), daemon=True,
                                              name="replay-buffer-save")
        self._buffer_saver.start()

    def _write_buffer(self, snapshot: dict) -> None:
        try:
            ReplayBuffer.write(self.run_dir / "replay_buffer.npz", snapshot)
        except Exception as exc:  # noqa: BLE001 - reported by _wait_for_buffer_save
            self._buffer_error = exc

    def _wait_for_buffer_save(self) -> None:
        saver = getattr(self, "_buffer_saver", None)
        if saver is not None:
            saver.join()
            self._buffer_saver = None
        error, self._buffer_error = getattr(self, "_buffer_error", None), None
        if error is not None:
            raise RuntimeError(f"could not save the replay buffer: {error}") from error

    def _save_games(self, name: str, iteration: int, kind: str, records: list[dict],
                    players: tuple[str, str] | None = None) -> None:
        """Store game move lists (``runs/<run>/games/*.json``) for replay in the GUI."""
        if not records:
            return
        games = []
        for r in records:
            p = r.get("players", players) or ("?", "?")
            games.append({"moves": [int(m) for m in r["moves"]], "winner": int(r["winner"]),
                          "players": list(p), "opening": int(r.get("opening", 0))})
        out = {"kind": kind, "iteration": iteration, "game": self.game.name, "board_size": self.cfg.game.board_size,
               "created": time.time(), "games": games}
        (self.run_dir / "games").mkdir(exist_ok=True)
        write_json_atomic(self.run_dir / "games" / name, out)

    def _save_best(self, iteration: int) -> None:
        self.best_model.load_state_dict(self.model.state_dict())
        self.best_iteration = iteration
        save_checkpoint(self.ckpt_dir / "best.pt", self.best_model, self.cfg, iteration)

    # ------------------------------------------------------------ main loop
    def _status(self, state: str, phase: str = "", iteration: int | None = None, **extra) -> None:
        now = time.time()
        if phase != self._status_data.get("phase"):
            self._status_data["phase_started"] = now
        self._status_data.update({"state": state, "phase": phase, "updated": now, **extra})
        if iteration is not None:
            self._status_data["iteration"] = iteration
        write_json_atomic(self.run_dir / STATUS_FILE, self._status_data)

    def run(self) -> None:
        cfg = self.cfg
        stop_file = self.run_dir / STOP_FILE
        stop_file.unlink(missing_ok=True)
        self._status_data = {"run_name": cfg.run_name, "pid": os.getpid(), "started": time.time(),
                             "iterations": cfg.train.iterations, "board_size": cfg.game.board_size,
                             "game": self.game.name,
                             "start_iteration": self.start_iteration, "device": str(self.device),
                             "selfplay_workers": self.selfplay.workers, "machine": machine_id()}
        self._status("running", "starting", self.start_iteration)
        restore = self._install_signal_handlers()
        if self.start_iteration == 0 and not (self.ckpt_dir / "best.pt").exists():
            self._save_best(0)
        final = "finished"
        try:
            for it in range(self.start_iteration, cfg.train.iterations):
                if stop_file.exists():
                    stop_file.unlink(missing_ok=True)
                    final = "stopped"
                    log.info("stop requested: stopping before iteration %d", it)
                    break
                self._iteration(it)
        except KeyboardInterrupt:
            final = "stopped"
            raise
        except BaseException as exc:
            final = "error"
            self._status_data["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            for sig, handler in restore.items():
                signal.signal(sig, handler)
            try:
                self._wait_for_buffer_save()
            except RuntimeError as exc:
                log.error("%s", exc)
            self._status(final, "")
            self.selfplay.close()
            self.metrics.close()
            close_file_logging()

    @staticmethod
    def _install_signal_handlers() -> dict:
        """Turn SIGTERM / SIGHUP (``kill <pid>``, closing the terminal window) into the same clean
        shutdown as Ctrl+C, so the status file says "stopped" instead of a stale "running"."""
        if threading.current_thread() is not threading.main_thread():
            return {}

        def _raise(signum, _frame):
            raise KeyboardInterrupt(f"signal {signum}")

        previous = {}
        for name in ("SIGTERM", "SIGHUP"):
            sig = getattr(signal, name, None)
            if sig is not None:
                previous[sig] = signal.signal(sig, _raise)
        return previous

    def _iteration(self, it: int) -> None:
        cfg = self.cfg
        t0 = time.perf_counter()
        metrics: dict[str, float] = {}

        # 1) self-play with the current (or gated best) network
        self._status("running", "self-play", it)
        actor = self.best_model if cfg.eval.gating else self.model
        actor.eval()
        sp = self.selfplay.run(actor, cfg.selfplay.games_per_iteration, seed=cfg.seed * 100_003 + it)
        self._save_games(f"selfplay_iter_{it:04d}.json", it, "self-play",
                         sp.game_records[: cfg.selfplay.save_games], players=("self-play", "self-play"))
        self.buffer.add(sp.planes, sp.policy, sp.value, it)
        lengths = np.asarray(sp.game_lengths) if sp.game_lengths else np.zeros(1)
        metrics.update({
            "selfplay/games": sp.games,
            "selfplay/samples": len(sp.value),
            "selfplay/avg_game_length": float(lengths.mean()),
            "selfplay/first_player_winrate": sp.first_player_wins / max(1, sp.games),
            **({"selfplay/draw_rate": sp.draws / max(1, sp.games)} if self.game.draws else {}),
            "selfplay/seconds": sp.elapsed,
            "selfplay/moves_per_sec": sp.moves / max(sp.elapsed, 1e-9),
            "selfplay/nn_positions_per_sec": sp.nn_positions / max(sp.elapsed, 1e-9),
            "buffer/size": len(self.buffer),
        })

        # 2) optimisation
        self._status("running", "training", it)
        t1 = time.perf_counter()
        if len(self.buffer) >= cfg.train.min_replay_size:
            if cfg.train.steps_per_iteration > 0:
                steps = cfg.train.steps_per_iteration
            else:
                steps = max(1, math.ceil(len(sp.value) * cfg.train.sample_reuse / cfg.train.batch_size))
            indices = None
            if cfg.train.replay_window_iterations > 0:
                indices = self.buffer.valid_indices(it - cfg.train.replay_window_iterations + 1)
            try:
                train_stats = self.trainer.train(self.buffer, steps, self.rng, indices)
                metrics.update({f"train/{k}": v for k, v in train_stats.items()})
                metrics["train/steps"] = steps
            except NonFiniteLoss as exc:
                self._recover_from_divergence(it, exc)
                metrics["train/diverged"] = 1.0
                metrics["train/lr_after_recovery"] = cfg.train.lr
        metrics["train/seconds"] = time.perf_counter() - t1

        # 3) evaluation / gating
        if cfg.eval.every > 0 and (it + 1) % cfg.eval.every == 0:
            self._status("running", "evaluation", it)
            metrics.update(self._evaluate(it))

        self._save(it)
        metrics["iteration_seconds"] = time.perf_counter() - t0
        # context for the learning engine (strings are kept out of TensorBoard by MetricsWriter)
        # workers that played (more workers than games leaves some idle: their speed is not measured)
        busy = min(self.selfplay.workers, self.cfg.selfplay.games_per_iteration)
        metrics.update({"device": str(self.device), "selfplay/workers": busy,
                        "machine": machine_id()})
        self.metrics.write(it, metrics)
        if "train/loss" in metrics:
            train_part = "loss %.3f (pi %.3f v %.3f) lr %.2e" % (
                metrics["train/loss"], metrics["train/policy_loss"], metrics["train/value_loss"], metrics["train/lr"])
        else:
            train_part = ("training skipped: the loss diverged, learning rate lowered to %.2e" % cfg.train.lr
                          if "train/diverged" in metrics else
                          "no training yet (buffer %d < min_replay_size %d)" % (len(self.buffer), cfg.train.min_replay_size))
        log.info("iter %d | games %d samples %d len %.1f p1win %.2f | %s | %.1f mv/s | %.0fs",
                 it, sp.games, len(sp.value), metrics["selfplay/avg_game_length"],
                 metrics["selfplay/first_player_winrate"], train_part, metrics["selfplay/moves_per_sec"],
                 metrics["iteration_seconds"])

    def _evaluate(self, it: int) -> dict[str, float]:
        cfg, ev = self.cfg, self.cfg.eval
        out: dict[str, float] = {}
        # The networks do not change during an evaluation: cache their answers (match games share many
        # positions, above all after the short random openings). Results are identical, only faster.
        cand = Player("candidate", NeuralEvaluator(self.model, self.device, EVAL_CACHE), ev.simulations)
        best = Player("best", NeuralEvaluator(self.best_model, self.device, EVAL_CACHE), ev.simulations)
        res = play_match(cand, best, cfg.mcts, cfg.game.board_size, ev.games, ev.opening_moves, seed=it,
                         game=self.game.name)
        self._save_games(f"eval_iter_{it:04d}.json", it, "evaluation",
                         [{"moves": r["moves"], "winner": r["winner"], "opening": r["opening"],
                           "players": ("candidate", f"best@{self.best_iteration}")[::r["a_colour"]]}
                          for r in res.records])
        log.info("eval  %s (best = iteration %d)", res.summary("candidate", "best"), self.best_iteration)
        out["eval/vs_best_score"] = res.score
        out["eval/vs_best_elo"] = res.elo
        accepted = res.score >= ev.gating_threshold if ev.gating else res.score > 0.5
        if accepted:
            self._save_best(it)
            log.info("eval  new best network: iteration %d", it)
        out["eval/accepted"] = float(accepted)
        if ev.baseline == "rollout":
            base = Player("rollout", RolloutEvaluator(1, seed=it), ev.baseline_simulations)
            res_b = play_match(cand, base, cfg.mcts, cfg.game.board_size, ev.games, ev.opening_moves,
                               seed=it + 1, game=self.game.name)
            log.info("eval  %s", res_b.summary("candidate", f"mcts-rollout-{ev.baseline_simulations}"))
            out["eval/vs_rollout_score"] = res_b.score
            out["eval/vs_rollout_elo"] = res_b.elo
        return out
