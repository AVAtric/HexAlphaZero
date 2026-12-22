"""Command line interface. Without a command HexAlphaZero opens its graphical interface.

Examples::

    hexalphazero                                   # the GUI (same as: python -m hexzero / python main.py)
    hexalphazero gui --root ~/my-hex-project       # the GUI for another project folder
    hexalphazero train --template hex7
    hexalphazero train --set run_name=hex7 --resume
    hexalphazero train --template smoke --set train.iterations=3
    hexalphazero train --config my_settings.toml
    hexalphazero runs                              # training runs with state and size on disk
    hexalphazero stop hex7                         # stop after the current iteration (--now: at once)
    hexalphazero clean hex7                        # free disk space of a run (or --all)
    hexalphazero delete hex7 --yes
    hexalphazero templates
    hexalphazero insights
    hexalphazero play  runs/hex7/checkpoints/best.pt --human first
    hexalphazero arena runs/hex7/checkpoints/best.pt rollout --games 40
    hexalphazero plot  runs/hex7

Every project command works in the same project folder as the window: ``--root``, else
$HEXALPHAZERO_HOME, else the current folder if it is a project, else ~/HexAlphaZero.

From a source checkout, ``python -m hexzero <command>`` and ``python main.py <command>`` are the same.
"""
from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing
import os
import sys
from pathlib import Path

from . import __version__
from .runtime import BUNDLED_PRETRAINED_DIR, default_root, ensure_streams, prepare_root


def _project(args: argparse.Namespace) -> Path:
    """The project folder of a command (see the module docstring)."""
    return prepare_root((args.root or default_root()).expanduser().resolve())

def _cmd_train(args: argparse.Namespace) -> None:
    from .config import load_config
    from .pipeline import AlphaZeroPipeline
    from .templates import LEGACY_DIR, TEMPLATES_DIR, TemplateError, TemplateStore

    if args.config is not None:  # relative to where the command was typed, before changing folder
        args.config = args.config.expanduser().resolve()
    os.chdir(_project(args))  # runs/, templates/ and learning/ are relative to the project folder
    config, template = args.config, None
    if args.template:
        if config is not None:
            sys.exit("error: use either --template or --config")
        store = TemplateStore(Path("."))
        try:
            config, template = store.path(args.template), args.template
        except TemplateError as exc:
            sys.exit(f"error: {exc}. Available: {', '.join(t['name'] for t in store.list())}")
    elif config is not None and not Path(config).exists() and Path(config).parent.name in (LEGACY_DIR, TEMPLATES_DIR):
        try:  # old paths such as configs/hex7.toml (the folder was renamed in 0.3, base templates moved in 0.4)
            config, template = TemplateStore(Path(".")).path(Path(config).stem), Path(config).stem
            print(f"note: using template '{template}' (use --template {template})", file=sys.stderr)
        except TemplateError:
            pass
    if args.resume and config is None:
        # continue with the run's own stored settings (run_name / runs_dir may come from --set)
        stored = load_config(None, args.set).run_dir / "config.json"
        if stored.exists():
            config = stored
    try:  # configuration mistakes: a short message instead of a traceback
        cfg = load_config(config, args.set)
        pipeline = AlphaZeroPipeline(cfg, resume=args.resume, template=template)
    except (FileExistsError, FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"error: {exc.args[0] if isinstance(exc, KeyError) and exc.args else exc}")
    try:
        pipeline.run()
    except KeyboardInterrupt:  # Ctrl+C, SIGTERM or SIGHUP: the pipeline already saved its status
        print("training interrupted; resume with --resume", file=sys.stderr)
        sys.exit(130)


def _cmd_play(args: argparse.Namespace) -> None:
    from .agent import AlphaZeroAgent

    agent = AlphaZeroAgent.from_checkpoint(args.checkpoint, args.sims, args.device)
    game, size = agent.game, agent.board_size
    human = {"first": 1, "second": -1, "none": 0}[args.human]
    state = agent.new_game()
    print(f"{game.title} on {game.size_label(size)}. Enter moves like {game.notation}. 'quit' to stop.")
    while not state.is_terminal():
        print()
        print(state.render())
        if state.to_play == human:
            try:
                text = input(f"Your move ({game.player(human)}): ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if text.lower() in ("quit", "exit", "q"):
                return
            try:
                state.play(game.parse_move(text, size, state))
            except ValueError as exc:
                print(f"  {exc}")
        else:
            info = agent.analyse(state)
            print(f"AI plays {game.move_text(state, info.action)}  ({info.describe(state, game)})")
            state.play(info.action)
    print()
    print(state.render())
    print("Draw." if state.winner == 0 else
          f"Winner: {game.player(state.winner)} ({'first' if state.winner == 1 else 'second'} player)")


def _cmd_templates(args: argparse.Namespace) -> None:
    from .advisor import estimate
    from .games import game_of, get_game
    from .learning import LearningEngine
    from .templates import TemplateStore

    root = _project(args)
    knowledge = LearningEngine(root).knowledge()
    for t in TemplateStore(root).list():
        if "error" in t:
            print(f"{t['name']:<16} ERROR {t['error']}")
            continue
        v = t["values"]
        est = estimate(v, knowledge)
        kind = "base" if t["base"] else ("adaptive" if t["adaptive"] else "user")
        board = get_game(game_of(v)).board_text(v["game"]["board_size"])
        print(f"{t['name']:<16} {kind:<8} {board:<16} "
              f"net {v['model']['blocks']}x{v['model']['channels']:<4} sims {v['mcts']['num_simulations']:<5} "
              f"iterations {v['train']['iterations']:<5} ~{est['total_hours']:.1f} h ({est['confidence']})")
        if t.get("description"):
            print(f"{'':<16} {t['description']}")


def _cmd_insights(args: argparse.Namespace) -> None:
    from .learning import LearningEngine

    k = LearningEngine(_project(args)).knowledge()
    print(f"Learned from {k['runs_analysed']} run(s), {k['iterations_analysed']} iterations.")
    for model, info in k["speed"].items():
        if "note" in info:
            print(f"  {model}: {info['note']}")
    if not k["insights"]:
        print("No findings yet: they appear once runs have produced enough data.")
    for ins in k["insights"]:
        print(f"\n[{ins['confidence']}] {ins['title']}")
        print(f"  {ins['detail']}")
        if ins.get("changes"):
            print("  recommended: " + ", ".join(f"{k}={v}" for k, v in ins["changes"].items()))


def _services(args: argparse.Namespace):
    from .services import Services
    return Services(_project(args))


def _fail(exc: Exception) -> None:
    sys.exit(f"error: {exc}")


def _cmd_runs(args: argparse.Namespace) -> None:
    from .games import game_of_item, get_game
    from .utils import size_text
    s = _services(args)
    runs = s.ws.runs()
    print(f"Project folder: {s.root}")
    if not runs:
        print("No training runs yet. Start one with:  hexalphazero train --template hex7")
        return
    print(f"{'run':<24} {'state':<12} {'iterations':>11}  {'board':<16} {'on disk':>10} {'freeable':>10}")
    for r in runs:
        u = s.ws.disk_usage(r["name"])
        board = get_game(game_of_item(r)).board_text(r["board_size"]) if r["board_size"] else "?"
        print(f"{r['name']:<24} {r['status'].get('state', '?'):<12} {r['completed']:>5} / {r['iterations'] or '?':<5}"
              f"  {board:<16} {size_text(u['total']):>10} {size_text(u['freeable']):>10}")


def _cmd_stop(args: argparse.Namespace) -> None:
    from .services import ServiceError
    try:
        r = _services(args).training.stop(args.run, force=args.now)
    except ServiceError as exc:
        _fail(exc)
    print(f"{args.run}: stopped" if args.now else f"{args.run}: stops after the current iteration")
    if args.now and r.get("killed") is None:
        print("(no running process was found)")


def _cmd_clean(args: argparse.Namespace) -> None:
    from .utils import size_text
    from .services import ServiceError
    s = _services(args)
    names = [r["name"] for r in s.ws.runs() if r["status"].get("state") not in ("running", "active")] \
        if args.all else args.runs
    if not names:
        _fail(ValueError("name one or more runs, or --all"))
    total = 0
    for name in names:
        try:
            r = s.ws.clean_run(name)
        except ServiceError as exc:
            print(f"{name}: {exc}", file=sys.stderr)
            continue
        total += r["freed"]
        print(f"{name}: freed {size_text(r['freed'])}")
    print(f"total freed: {size_text(total)}")


def _cmd_delete(args: argparse.Namespace) -> None:
    from .utils import size_text
    from .services import ServiceError
    if not args.yes:
        _fail(ValueError(f"this deletes {', '.join(args.runs)} with all networks and games; add --yes to confirm"))
    s = _services(args)
    for name in args.runs:
        try:
            r = s.ws.delete_run(name)
        except ServiceError as exc:
            _fail(exc)
        print(f"{name}: deleted ({size_text(r['freed'])})")


def _make_player(spec: str, sims: int, device: str, name: str):
    from .arena import Player
    from .evaluator import NeuralEvaluator, RolloutEvaluator
    from .utils import model_from_checkpoint, resolve_device

    if spec == "rollout":
        return Player(name, RolloutEvaluator(1), sims), None
    if spec == "random":
        return Player(name, None, 0), None
    dev = resolve_device(device)
    model, cfg, _ = model_from_checkpoint(spec, dev)
    return Player(name, NeuralEvaluator(model, dev, 50_000), sims), cfg


def _cmd_arena(args: argparse.Namespace) -> None:
    from .arena import play_match
    from .config import Config
    from .games import get_game

    a, cfg_a = _make_player(args.a, args.sims, args.device, "A")
    b, cfg_b = _make_player(args.b, args.sims_b or args.sims, args.device, "B")
    if cfg_a and cfg_b and (cfg_a.game.name, cfg_a.game.board_size) != (cfg_b.game.name, cfg_b.game.board_size):
        sys.exit(f"error: A plays {cfg_a.game.name} {cfg_a.game.board_size}x{cfg_a.game.board_size}, "
                 f"B plays {cfg_b.game.name} {cfg_b.game.board_size}x{cfg_b.game.board_size}")
    cfg = cfg_a or cfg_b or Config()
    if not (cfg_a or cfg_b):
        cfg.game.name = args.game
        cfg.game.board_size = get_game(args.game).default_size
    if args.size:
        cfg.game.board_size = args.size
    try:
        get_game(cfg.game.name).check_size(cfg.game.board_size)
    except ValueError as exc:
        sys.exit(f"error: {exc}")
    res = play_match(a, b, cfg.mcts, cfg.game.board_size, args.games, args.opening_moves, seed=args.seed,
                     game=cfg.game.name)
    print(res.summary(args.a, args.b))
    print(f"A won {res.wins_as_first}/{res.games_as_first} as first player and "
          f"{res.wins - res.wins_as_first}/{res.games - res.games_as_first} as second player")


def _cmd_plot(args: argparse.Namespace) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(args.run_dir)
    rows = [json.loads(line) for line in open(run_dir / "metrics.jsonl", encoding="utf-8")]
    panels = [
        ("Loss", ["train/policy_loss", "train/value_loss"]),
        ("Policy KL / entropy", ["train/policy_kl", "train/policy_entropy"]),
        ("Self-play", ["selfplay/avg_game_length"]),
        ("First-player win rate", ["selfplay/first_player_winrate"]),
        ("Score vs best / rollout", ["eval/vs_best_score", "eval/vs_rollout_score"]),
        ("Learning rate", ["train/lr"]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (title, keys) in zip(axes.flat, panels):
        for k in keys:
            pts = [(r["iteration"], r[k]) for r in rows if k in r]
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, marker="o" if len(pts) < 30 else None, label=k.split("/")[-1])
        ax.set_title(title)
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    out = run_dir / "metrics.png"
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


def _cmd_gui(args: argparse.Namespace) -> None:
    try:  # part of Python, but some Linux distributions ship it as a separate package
        importlib.import_module("tkinter")
    except ImportError:
        sys.exit("error: the window needs Tkinter, which this Python lacks. Install it, e.g. on Debian/Ubuntu:\n"
                 "  sudo apt install python3-tk\n"
                 "or use the downloadable application, which includes it. The command line works without it.")
    from .desktop import run_gui
    code = run_gui(args.root, smoke_test=args.smoke_test)
    if code:
        sys.exit(code)


def build_parser() -> argparse.ArgumentParser:
    from .games import GAMES

    parser = argparse.ArgumentParser(
        prog="hexalphazero", description="HexAlphaZero: AlphaZero reinforcement learning for the board games " + ", ".join(g.title for g in GAMES.values()) + ". "
        "Without a command the graphical interface opens.")
    parser.add_argument("--version", action="version", version=f"HexAlphaZero {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")

    p = sub.add_parser("gui", help="open the graphical interface (default)")
    p.add_argument("--root", type=Path, default=None,
                   help="project folder with runs/ and templates/ (default: the current folder if it is a "
                        "project, else ~/HexAlphaZero; or $HEXALPHAZERO_HOME)")
    p.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)  # CI: open every page, then exit
    p.set_defaults(func=_cmd_gui)

    root_help = "project folder (default: $HEXALPHAZERO_HOME, else the current folder if it is a project, " \
                "else ~/HexAlphaZero)"
    p = sub.add_parser("train", help="run the AlphaZero training loop")
    p.add_argument("--root", type=Path, default=None, help=root_help)
    p.add_argument("--template", default=None, help="name of a template (e.g. hex7; see the templates command)")
    p.add_argument("--config", type=Path, default=None, help="TOML config file (any path)")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override a config value (repeatable)")
    p.add_argument("--resume", action="store_true",
                   help="continue the run in <runs_dir>/<run_name> (without --config: with its stored settings)")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("runs", help="list the training runs with their state and size on disk")
    p.add_argument("--root", type=Path, default=None, help=root_help)
    p.set_defaults(func=_cmd_runs)

    p = sub.add_parser("stop", help="stop a training run after its current iteration")
    p.add_argument("run")
    p.add_argument("--now", action="store_true", help="end it at once (resume continues from the last checkpoint)")
    p.add_argument("--root", type=Path, default=None, help=root_help)
    p.set_defaults(func=_cmd_stop)

    p = sub.add_parser("clean", help="free disk space of finished or stopped runs (keeps the networks)")
    p.add_argument("runs", nargs="*")
    p.add_argument("--all", action="store_true", help="every run that is not training")
    p.add_argument("--root", type=Path, default=None, help=root_help)
    p.set_defaults(func=_cmd_clean)

    p = sub.add_parser("delete", help="delete training runs with all their files")
    p.add_argument("runs", nargs="+")
    p.add_argument("--yes", action="store_true", help="confirm the deletion")
    p.add_argument("--root", type=Path, default=None, help=root_help)
    p.set_defaults(func=_cmd_delete)

    p = sub.add_parser("templates", help="list the training templates with time estimates")
    p.add_argument("--root", type=Path, default=None, help=root_help)
    p.set_defaults(func=_cmd_templates)

    p = sub.add_parser("insights", help="show what the software has learned from past training runs")
    p.add_argument("--root", type=Path, default=None, help=root_help)
    p.set_defaults(func=_cmd_insights)

    p = sub.add_parser("play", help="play against a trained network in the terminal")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--human", choices=["first", "second", "none"], default="first")
    p.add_argument("--sims", type=int, default=400)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_cmd_play)

    p = sub.add_parser("arena", help="match two players (checkpoint paths, 'rollout' or 'random')")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--games", type=int, default=40)
    p.add_argument("--sims", type=int, default=200)
    p.add_argument("--sims-b", type=int, default=0, help="simulations for B (default: --sims)")
    p.add_argument("--opening-moves", type=int, default=2)
    p.add_argument("--size", type=int, default=0, help="board size (needed when no checkpoint is involved)")
    p.add_argument("--game", default="hex", choices=list(GAMES),
                   help="game when no checkpoint is involved (rollout vs random)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_cmd_arena)

    p = sub.add_parser("plot", help="plot metrics.jsonl of a run to metrics.png (needs matplotlib)")
    p.add_argument("run_dir", type=Path)
    p.set_defaults(func=_cmd_plot)
    return parser


def normalize_argv(argv: list[str]) -> list[str]:
    """No command means the GUI: ``hexalphazero`` and ``hexalphazero --root folder`` open it."""
    argv = [a for a in argv if not a.startswith("-psn_")]  # process serial number macOS may pass to apps
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help", "--version")):
        return ["gui", *argv]
    return argv


MIN_PYTHON = (3, 14)


def main(argv: list[str] | None = None) -> None:
    if sys.version_info < MIN_PYTHON:  # e.g. started from an old environment in an IDE
        sys.exit(f"error: HexAlphaZero needs Python {'.'.join(map(str, MIN_PYTHON))} or newer; this is "
                 f"Python {sys.version.split()[0]} ({sys.executable}). See the README, Installation.")
    multiprocessing.freeze_support()  # executables: self-play worker processes re-enter here
    ensure_streams()
    args = build_parser().parse_args(normalize_argv(sys.argv[1:] if argv is None else list(argv)))
    for name in ("checkpoint", "a", "b"):
        value = getattr(args, name, None)
        bundled = BUNDLED_PRETRAINED_DIR / Path(str(value)).name
        if value is not None and not Path(value).is_file() and Path(value).parent.name == "pretrained" \
                and bundled.is_file():  # pretrained/hex7_iter25.pt works before the GUI copied it
            setattr(args, name, bundled)
            value = bundled
        if value is not None and str(value) not in ("rollout", "random") and not Path(value).is_file():
            sys.exit(f"error: checkpoint not found: {value}\n"
                     f"Train first, e.g.  hexalphazero train --template hex7")
    args.func(args)


if __name__ == "__main__":
    main()
