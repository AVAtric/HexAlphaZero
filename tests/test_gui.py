import json
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from hexzero.config import load_config  # noqa: E402
from hexzero.gui.services import (Analyzer, JobManager, ServiceError, Workspace, fit_elo,  # noqa: E402
                                  opening_statistics)
from hexzero.pipeline import STOP_FILE, AlphaZeroPipeline  # noqa: E402

TINY = ["tensorboard=false", "game.board_size=4", "model.channels=8", "model.blocks=1",
        "mcts.num_simulations=8", "mcts.fast_simulations=4", "mcts.full_search_prob=1.0",
        "selfplay.games_per_iteration=4", "selfplay.concurrent_games=4", "selfplay.num_workers=0",
        "train.batch_size=8", "train.min_replay_size=4", "train.warmup_steps=1",
        "eval.every=1", "eval.games=2", "eval.simulations=4", "eval.baseline=none"]


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("project")
    (root / "configs").mkdir()
    (root / "configs" / "tiny.toml").write_text('run_name = "tiny"\n[game]\nboard_size = 4\n')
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
    assert {c["name"] for c in ws.configs()} == {"tiny"}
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


def test_http_api(project):
    try:
        from fastapi.testclient import TestClient
    except Exception:  # the test client needs an extra HTTP package
        pytest.skip("fastapi test client unavailable")
    from hexzero.gui.server import create_app

    c = TestClient(create_app(project))
    assert c.get("/").status_code == 200
    assert c.get("/static/app.js").headers["cache-control"] == "no-cache"
    assert c.get("/api/runs").json()[0]["name"] == "tiny"
    r = c.post("/api/analyse", json={"player": "runs/tiny/checkpoints/best.pt", "size": 4, "moves": [], "simulations": 10})
    assert r.status_code == 200 and 0 <= r.json()["best"] < 16
    assert c.post("/api/analyse", json={"player": "runs/tiny/checkpoints/best.pt", "size": 4, "moves": [0, 0]}).status_code == 400
    assert c.get("/api/games/file", params={"path": "../x.json"}).status_code == 403
    assert c.post("/api/train/start", json={"run_name": "tiny", "config": "configs/tiny.toml"}).status_code == 409
    saved = c.post("/api/games/save", json={"size": 4, "moves": [0, 1], "players": ["a", "b"]}).json()
    assert c.get("/api/games/file", params={"path": saved["path"]}).json()["games"][0]["moves"] == [0, 1]
    assert c.get("/api/unknown").status_code == 404
