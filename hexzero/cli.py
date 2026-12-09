"""Command line interface.

Examples::

    python -m hexzero train --config configs/hex7.toml
    python -m hexzero train --config configs/hex7.toml --resume
    python -m hexzero train --config configs/smoke.toml --set train.iterations=3
    python -m hexzero play  runs/hex7/checkpoints/best.pt --human first
    python -m hexzero arena runs/hex7/checkpoints/best.pt rollout --games 40
    python -m hexzero plot  runs/hex7
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cmd_train(args: argparse.Namespace) -> None:
    from .config import load_config
    from .pipeline import AlphaZeroPipeline

    config = args.config
    if args.resume and config is None:
        # continue with the run's own stored settings (run_name / runs_dir may come from --set)
        stored = load_config(None, args.set).run_dir / "config.json"
        if stored.exists():
            config = stored
    try:  # configuration mistakes: a short message instead of a traceback
        cfg = load_config(config, args.set)
        pipeline = AlphaZeroPipeline(cfg, resume=args.resume)
    except (FileExistsError, FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"error: {exc.args[0] if isinstance(exc, KeyError) and exc.args else exc}")
    try:
        pipeline.run()
    except KeyboardInterrupt:  # Ctrl+C, SIGTERM or SIGHUP: the pipeline already saved its status
        print("training interrupted; resume with --resume", file=sys.stderr)
        sys.exit(130)


def _cmd_play(args: argparse.Namespace) -> None:
    from .agent import AlphaZeroAgent
    from .game import HexState, action_to_str, str_to_action
    from .utils import load_checkpoint

    agent = AlphaZeroAgent.from_checkpoint(args.checkpoint, args.sims, args.device)
    size = int(load_checkpoint(args.checkpoint)["config"]["game"]["board_size"])
    human = {"first": 1, "second": -1, "none": 0}[args.human]
    state = HexState(size)
    print("Moves are entered as column letter + row number, e.g. 'c3'. 'quit' to stop.")
    while not state.is_terminal():
        print()
        print(state.render())
        if state.to_play == human:
            try:
                text = input(f"Your move ({'X' if human == 1 else 'O'}): ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if text.lower() in ("quit", "exit", "q"):
                return
            try:
                state.play(str_to_action(text, size))
            except ValueError as exc:
                print(f"  {exc}")
        else:
            info = agent.analyse(state)
            print(f"AI plays {action_to_str(info.action, size)}  ({info.describe(size)})")
            state.play(info.action)
    print()
    print(state.render())
    print(f"Winner: {'X (first player)' if state.winner == 1 else 'O (second player)'}")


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

    a, cfg_a = _make_player(args.a, args.sims, args.device, "A")
    b, cfg_b = _make_player(args.b, args.sims_b or args.sims, args.device, "B")
    cfg = cfg_a or cfg_b or Config()
    if args.size:
        cfg.game.board_size = args.size
    res = play_match(a, b, cfg.mcts, cfg.game.board_size, args.games, args.opening_moves, seed=args.seed)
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
    try:
        from .gui.server import serve
    except ImportError as exc:
        sys.exit(f"error: the GUI needs extra packages ({exc.name}). Install them with:\n"
                 f"  pip install -r requirements.txt")
    serve(args.root, args.host, args.port, not args.no_browser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hexzero", description="AlphaZero for the game of Hex")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="run the AlphaZero training loop")
    p.add_argument("--config", type=Path, default=None, help="TOML config file")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override a config value (repeatable)")
    p.add_argument("--resume", action="store_true",
                   help="continue the run in <runs_dir>/<run_name> (without --config: with its stored settings)")
    p.set_defaults(func=_cmd_train)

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
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_cmd_arena)

    p = sub.add_parser("gui", help="start the web GUI (training control, play, review, analysis)")
    p.add_argument("--host", default="127.0.0.1",
                   help="interface to bind (0.0.0.0 makes the GUI reachable from other machines)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    p.add_argument("--root", type=Path, default=Path("."), help="project directory (contains runs/, configs/)")
    p.set_defaults(func=_cmd_gui)

    p = sub.add_parser("plot", help="plot metrics.jsonl of a run to metrics.png")
    p.add_argument("run_dir", type=Path)
    p.set_defaults(func=_cmd_plot)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    for name in ("checkpoint", "a", "b"):
        value = getattr(args, name, None)
        if value is not None and str(value) not in ("rollout", "random") and not Path(value).is_file():
            sys.exit(f"error: checkpoint not found: {value}\n"
                     f"Train first, e.g.  python -m hexzero train --config configs/hex7.toml")
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
