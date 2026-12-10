import json
import time
from pathlib import Path

import pytest

from hexzero.config import load_config  # noqa: E402
from hexzero.services.analysis import Analyzer  # noqa: E402
from hexzero.services.common import ServiceError  # noqa: E402
from hexzero.services.jobs import JobManager, fit_elo  # noqa: E402
from hexzero.services.workspace import Workspace, opening_statistics  # noqa: E402
from hexzero.pipeline import STOP_FILE, AlphaZeroPipeline  # noqa: E402

TINY = ["tensorboard=false", "game.board_size=4", "model.channels=8", "model.blocks=1",
        "mcts.num_simulations=8", "mcts.fast_simulations=4", "mcts.full_search_prob=1.0",
        "selfplay.games_per_iteration=4", "selfplay.concurrent_games=4", "selfplay.num_workers=0",
        "train.batch_size=8", "train.min_replay_size=4", "train.warmup_steps=1",
        "eval.every=1", "eval.games=2", "eval.simulations=4", "eval.baseline=none"]


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("project")
    (root / "templates").mkdir()
    (root / "templates" / "tiny.toml").write_text('run_name = "tiny"\n[game]\nboard_size = 4\n')
    cfg = load_config(None, [f"runs_dir={(root / 'runs').as_posix()}", "run_name=tiny", "train.iterations=2", *TINY])
    AlphaZeroPipeline(cfg).run()
    return root


def test_pipeline_writes_status_and_games(project):
    run = project / "runs" / "tiny"
    status = json.loads((run / "status.json").read_text())
    assert status["state"] == "finished" and status["iterations"] == 2
    files = sorted(p.name for p in (run / "games").glob("*.json"))
    assert "selfplay_iter_0000.json" in files and "eval_iter_0001.json" in files
    data = json.loads((run / "games" / "selfplay_iter_0000.json").read_text())
    assert data["board_size"] == 4 and len(data["games"]) == 4
    assert all(g["winner"] in (1, -1) and g["moves"] for g in data["games"])


def test_stop_file_stops_after_current_iteration(tmp_path):
    cfg = load_config(None, [f"runs_dir={tmp_path.as_posix()}", "run_name=stop", "train.iterations=10", *TINY,
                             "eval.every=0"])
    pipe = AlphaZeroPipeline(cfg)
    original = pipe._iteration

    def iteration_then_request_stop(it):
        original(it)
        (tmp_path / "stop" / STOP_FILE).touch()

    pipe._iteration = iteration_then_request_stop
    pipe.run()
    rows = (tmp_path / "stop" / "metrics.jsonl").read_text().strip().splitlines()
    assert len(rows) == 1
    assert json.loads((tmp_path / "stop" / "status.json").read_text())["state"] == "stopped"
    assert not (tmp_path / "stop" / STOP_FILE).exists()


def test_workspace_listing_and_safety(project):
    ws = Workspace(project)
    runs = ws.runs()
    assert [r["name"] for r in runs] == ["tiny"] and runs[0]["completed"] == 2
    labels = {c["label"] for c in ws.checkpoints()}
    assert {"tiny/best", "tiny/latest"} <= labels
    detail = ws.run_detail("tiny")
    assert len(detail["metrics"]) == 2 and detail["games"]
    with pytest.raises(ServiceError):
        ws.resolve("../outside.json")
    with pytest.raises(ServiceError):
        ws.run_dir("../x")
    stats = opening_statistics(ws, "tiny")
    assert stats["games"] == 8 and abs(sum(stats["first_move_share"]) - 1) < 1e-6


def test_analyzer_positions(project):
    ws = Workspace(project)
    an = Analyzer(ws)
    ckpt = "runs/tiny/checkpoints/best.pt"
    a = an.analyse(ckpt, 4, [5], 20, seed=0)
    assert a["to_play"] == -1 and a["best"] != 5 and abs(sum(a["visits"]) - 1) < 1e-6
    raw = an.analyse(ckpt, 4, [], 0)
    assert "visits" not in raw and abs(sum(raw["prior"]) - 1) < 1e-5
    board = [0] * 16
    board[0] = board[1] = board[2] = 1
    free = an.analyse(ckpt, 4, [], 30, board=board, to_play=1)
    assert free["best"] == 3  # completes the top row
    with pytest.raises(ServiceError):
        an.analyse(ckpt, 5, [], 10)  # wrong board size
    with pytest.raises(ServiceError):
        an.analyse(ckpt, 4, [1, 1], 10)  # illegal move
    assert an.analyse("random", 4, [0], 0)["best"] != 0


def test_match_and_tournament_jobs(project):
    ws = Workspace(project)
    jobs = JobManager(ws, Analyzer(ws))
    m = jobs.start_match("rollout", "random", 4, 30, 0, 4, 1, 0)
    t = jobs.start_tournament(["runs/tiny/checkpoints/best.pt", "rollout", "random"], 2, 10, 4, 1, 0)
    for job in (m, t):
        for _ in range(600):
            state = jobs.get(job["id"])
            if state["state"] != "running":
                break
            time.sleep(0.05)
        assert state["state"] == "finished", state["message"]
        assert ws.load_games(state["result"]["file"])["games"]
    assert jobs.get(m["id"])["result"]["games"] == 4
    assert len(jobs.get(t["id"])["result"]["ratings"]) == 3


def test_fit_elo():
    assert fit_elo(["a", "b"], {}) == [0.0, 0.0]
    a, b = fit_elo(["a", "b"], {(0, 1): (15, 5)})
    assert a > 0 > b and abs(a + b) < 1e-6
    r = fit_elo(["a", "b", "c"], {(0, 1): (10, 0), (1, 2): (10, 0), (0, 2): (10, 0)})
    assert r[0] > r[1] > r[2]


def test_services_facade(project):
    """What the desktop window calls: listings, analysis with control-room detail, safety checks."""
    from hexzero.services import Services

    s = Services(project)
    assert s.ws.runs()[0]["name"] == "tiny" and s.run_detail("tiny")["pending_device"] is None
    net = "runs/tiny/checkpoints/best.pt"
    assert 0 <= s.analyzer.analyse(net, 4, [], 10)["best"] < 16
    with pytest.raises(ServiceError):
        s.analyzer.analyse(net, 4, [0, 0], 10)  # illegal: the same cell twice
    d = s.analyzer.analyse(net, 4, [5], 40, detail=True)
    # control room: the search is recorded while it develops, ending at the full simulation count
    assert d["trace"][-1]["simulations"] == 40 and d["trace"][-1]["best"] == d["best"]
    assert [t["simulations"] for t in d["trace"]] == sorted(t["simulations"] for t in d["trace"])
    assert d["tree"]["nodes"] >= 2 and d["lines"] and d["lines"][0]["line"][0] == d["lines"][0]["move"]
    with pytest.raises(ServiceError) as exc:
        s.ws.load_games("../x.json")
    assert exc.value.status == 403
    with pytest.raises(ServiceError) as exc:
        s.training.start("tiny", "tiny", False, [])
    assert exc.value.status == 409  # exists: resume or another name
    with pytest.raises(ServiceError) as exc:
        s.training.start("missing", "x", False, [])
    assert exc.value.status == 404
    path = s.save_game("a vs b", 4, [0, 1], 0, ["a", "b"])
    assert s.ws.load_games(path)["games"][0]["moves"] == [0, 1]
    assert {f["key"] for f in s.templates.schema()["fields"]} >= {"game.board_size", "train.iterations"}


# ------------------------------------------------------------------ training process control
def _write_status(run: Path, **status) -> None:
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(load_config(None, TINY).to_dict()))
    (run / "status.json").write_text(json.dumps(status))


def test_run_status_detects_dead_and_reused_pids(tmp_path):
    psutil = pytest.importorskip("psutil")
    import os
    ws = Workspace(tmp_path)
    me = psutil.Process(os.getpid())
    # this process exists, but was created long after the run "started": a reused PID
    _write_status(tmp_path / "runs" / "a", state="running", phase="self-play", pid=os.getpid(),
                  started=me.create_time() - 3600)
    assert ws.run_status(tmp_path / "runs" / "a")["state"] == "interrupted"
    _write_status(tmp_path / "runs" / "b", state="running", phase="self-play", pid=os.getpid(),
                  started=me.create_time() + 1)
    assert ws.run_status(tmp_path / "runs" / "b")["state"] == "running"
    _write_status(tmp_path / "runs" / "c", state="running", phase="launching", pid=2 ** 22 + 12345,
                  started=time.time())
    st = ws.run_status(tmp_path / "runs" / "c")
    assert st["state"] == "error" and st["error"]


def test_log_shows_only_errors_of_the_last_launch(tmp_path):
    ws = Workspace(tmp_path)
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    (run / "train.log").write_text("line\n")
    (run / "console.log").write_text("=== 1 cmd\nTraceback (most recent call last):\nValueError: old\n"
                                     "=== 2 cmd\nnormal output\n")
    assert ws.run_log("r") == ["line"]
    with open(run / "console.log", "a") as fh:
        fh.write("Traceback (most recent call last):\n  File x\nKeyError: new\n")
    assert ws.run_log("r")[-1] == "KeyError: new" and "ValueError: old" not in ws.run_log("r")


def test_start_validates_and_resume_uses_the_runs_own_config(tmp_path):
    from hexzero.services.training import TrainingManager
    ws = Workspace(tmp_path)
    tm = TrainingManager(ws)
    with pytest.raises(ServiceError, match="invalid configuration"):
        tm.start(None, "x", False, ["mcts.no_such_key=1"])
    with pytest.raises(ServiceError, match="no checkpoint"):
        tm.start(None, "x", True, [])
    assert not (tmp_path / "runs" / "x" / "status.json").exists()


def test_resume_of_a_run_stopped_before_its_first_checkpoint(tmp_path):
    """A stop (or device switch) during the first iteration leaves settings but no checkpoint."""
    from hexzero.services.training import TrainingManager
    ws = Workspace(tmp_path)
    run = tmp_path / "runs" / "early"
    run.mkdir(parents=True)
    cfg = load_config(None, [f"runs_dir={(tmp_path / 'runs').as_posix()}", "run_name=early", *TINY,
                             "train.iterations=1", "eval.every=0", "model.channels=12"])
    (run / "config.json").write_text(json.dumps(cfg.to_dict()))
    tm = TrainingManager(ws)
    tm.start(None, "early", True, [])
    for _ in range(1200):
        if ws.run_status(run)["state"] not in ("running", "unknown"):
            break
        time.sleep(0.1)
    assert ws.run_status(run)["state"] == "finished", (run / "console.log").read_text(encoding="utf-8")[-3000:]
    assert json.loads((run / "config.json").read_text())["model"]["channels"] == 12  # its own settings


def test_pipeline_refuses_resume_with_a_different_network(tmp_path):
    base = [f"runs_dir={tmp_path.as_posix()}", "run_name=r", "train.iterations=1", *TINY, "eval.every=0"]
    AlphaZeroPipeline(load_config(None, base)).run()
    with pytest.raises(ValueError, match="cannot resume"):
        AlphaZeroPipeline(load_config(None, [*base, "model.channels=16"]), resume=True)


def test_kill_ends_a_training_run_with_all_its_workers(tmp_path):
    psutil = pytest.importorskip("psutil")
    from hexzero.services.training import TrainingManager
    ws = Workspace(tmp_path)
    tm = TrainingManager(ws)
    slow = [*TINY, "selfplay.num_workers=2", "selfplay.games_per_iteration=400", "train.iterations=50"]
    info = tm.start(None, "k", False, slow)
    run = tmp_path / "runs" / "k"
    assert ws.run_status(run)["state"] == "running"  # visible at once ("launching")
    assert [r["name"] for r in ws.runs()] == ["k"]
    parent = psutil.Process(info["pid"])
    workers = []
    for _ in range(600):  # wait until the pipeline runs self-play on its worker processes
        st = ws.run_status(run)
        assert st["state"] == "running", (st, ws.run_log("k"))
        workers = [p for p in parent.children(recursive=True) if "resource_tracker" not in " ".join(p.cmdline())]
        if st.get("phase") == "self-play" and len(workers) >= 2:
            break
        time.sleep(0.1)
    assert st.get("phase") == "self-play" and workers, st
    res = tm.stop("k", force=True)
    assert res["killed"] == info["pid"]
    assert not parent.is_running() or parent.status() == psutil.STATUS_ZOMBIE
    gone, alive = psutil.wait_procs(workers, timeout=5)
    assert not alive
    st = ws.run_status(run)
    assert st["state"] == "stopped" and st["killed"]
    time.sleep(0.3)  # the watcher thread must not overwrite the final status
    assert ws.run_status(run)["state"] == "stopped"
    # killing again is harmless and a stopped run can be "stopped" no further
    assert tm.stop("k", force=True)["killed"] is None
    with pytest.raises(ServiceError):
        tm.stop("k", force=False)


def test_elo_interval_is_informative_for_perfect_scores():
    from hexzero.arena import MatchResult
    lo, hi = MatchResult(wins=6, losses=0).elo_ci95()
    assert 0 < lo < 400 and hi > 600  # 6-0 is strong evidence, but far from a precise +1200
    lo, hi = MatchResult(wins=10, losses=10).elo_ci95()
    assert lo < 0 < hi and abs(lo + hi) < 1e-6
    lo, hi = MatchResult(wins=0, losses=40).elo_ci95()
    assert lo == -1200 or lo < -600 and hi < -200


def test_analysis_device_can_be_changed(project):
    from hexzero.services.common import available_devices
    an = Analyzer(Workspace(project))
    assert an.device == "cpu"
    for dev in available_devices():
        assert an.set_device(dev) == {"device": dev}
        a = an.analyse("runs/tiny/checkpoints/best.pt", 4, [], 10, seed=0)
        assert 0 <= a["best"] < 16
    with pytest.raises(ServiceError):
        an.set_device("tpu")
    with pytest.raises(ServiceError):
        an.set_device("auto")


def test_switch_device_of_a_running_run(tmp_path):
    from hexzero.services.common import available_devices
    from hexzero.services.training import TrainingManager
    ws = Workspace(tmp_path)
    tm = TrainingManager(ws)
    with pytest.raises(ServiceError):
        tm.switch_device("nothing", "cpu")
    target = available_devices()[-1]  # mps on Apple silicon, cuda on a GPU machine, else cpu
    tm.start(None, "sw", False, [*TINY, "device=cpu", "train.iterations=30", "selfplay.games_per_iteration=60"])
    run = tmp_path / "runs" / "sw"
    for _ in range(600):
        st = ws.run_status(run)
        if st.get("phase") not in (None, "launching"):
            break
        time.sleep(0.1)
    assert st["device"] == "cpu"
    tm.switch_device("sw", target)
    for _ in range(1200):  # stops after the iteration, then resumes on the new device
        st = ws.run_status(run)
        if st.get("device", "").startswith(target) and st["state"] == "running" and "sw" not in tm.pending_device:
            break
        time.sleep(0.1)
    try:
        if not (st["state"] == "running" and st.get("device", "").startswith(target)):
            launched = tm.procs.get("sw")
            pytest.fail(f"the run did not restart on {target}: status {st}, pending {tm.pending_device}, "
                        f"first process exit code {launched.process.poll() if launched else None}\n"
                        + (run / "console.log").read_text(encoding="utf-8")[-4000:])
        assert json.loads((run / "config.json").read_text())["device"] == target
    finally:
        tm.stop("sw", force=True)
    assert ws.run_status(run)["state"] == "stopped"


def test_clean_and_delete_runs(tmp_path):
    cfg = load_config(None, [f"runs_dir={(tmp_path / 'runs').as_posix()}", "run_name=c", "train.iterations=3",
                             "train.checkpoint_milestone_every=2", *TINY])
    AlphaZeroPipeline(cfg).run()
    ws, run = Workspace(tmp_path), tmp_path / "runs" / "c"
    usage = ws.disk_usage("c")
    assert usage["total"] > 0 and 0 < usage["freeable"] < usage["total"]
    assert set(usage["parts"]) == {"checkpoints", "replay buffer", "games", "other"}
    freed = ws.clean_run("c")["freed"]
    assert freed == usage["freeable"] and ws.disk_usage("c")["freeable"] == 0
    names = sorted(p.name for p in (run / "checkpoints").glob("*.pt"))
    assert names == ["best.pt", "iter_0001.pt", "latest.pt"]  # iteration 2 of 3 is a milestone
    assert not (run / "replay_buffer.npz").exists() and (run / "metrics.jsonl").exists()
    # resuming after a clean-up works: the buffer is refilled by new games
    cfg = load_config(run / "config.json", ["train.iterations=4"])
    AlphaZeroPipeline(cfg, resume=True).run()
    assert json.loads((run / "status.json").read_text())["state"] == "finished"
    _write_status(run, state="running", pid=__import__("os").getpid(), started=time.time() - 5)
    with pytest.raises(ServiceError):  # never while it trains
        ws.delete_run("c")
    _write_status(run, state="finished")
    assert ws.delete_run("c")["freed"] > 0 and not run.exists()
    with pytest.raises(ServiceError):
        ws.clean_run("c")


def test_replace_file_waits_for_a_reader_on_windows(tmp_path, monkeypatch):
    """Windows refuses to replace a file another process has open; the write retries instead of failing."""
    from hexzero.fileio import replace_file
    target, tmp = tmp_path / "status.json", tmp_path / "status.json.tmp"
    target.write_text("old")
    tmp.write_text("new")
    real, calls = Path.replace, []

    def busy(self, other):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("[WinError 5] Access is denied")
        return real(self, other)

    def always_busy(self, other):
        raise PermissionError("[WinError 32] used by another process")

    monkeypatch.setattr(Path, "replace", busy)
    replace_file(tmp, target, wait=0)
    assert target.read_text() == "new" and len(calls) == 3
    tmp.write_text("x")
    monkeypatch.setattr(Path, "replace", always_busy)
    with pytest.raises(PermissionError):
        replace_file(tmp, target, attempts=2, wait=0)
    assert not tmp.exists()


def test_read_jsonl_reads_appended_lines_incrementally(tmp_path):
    from hexzero.services.common import read_jsonl
    p = tmp_path / "metrics.jsonl"
    p.write_text('{"iteration": 0}\n{"iteration": 1')
    assert read_jsonl(p) == [{"iteration": 0}]          # the half-written line is not read yet
    with open(p, "a") as fh:
        fh.write('}\n{"iteration": 2}\n')
    assert [r["iteration"] for r in read_jsonl(p)] == [0, 1, 2]
    p.write_text('{"iteration": 9}\n')                 # rewritten: read again from the start
    assert read_jsonl(p) == [{"iteration": 9}]
    p.unlink()
    assert read_jsonl(p) == []
