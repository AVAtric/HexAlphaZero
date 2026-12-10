"""Templates, the learning engine, the advisor (estimates, checks, wizard) and self-healing training."""
import dataclasses
import json
import math
import tomllib
from pathlib import Path

import pytest

from hexzero import advisor
from hexzero.config import Config, config_from_dict, load_config, validate
from hexzero.learning import LearningEngine, build_knowledge, changes_for, mann_whitney_p, summarize_run
from hexzero.pipeline import TEMPLATE_FILE, AlphaZeroPipeline, machine_id
from hexzero.runtime import BASE_TEMPLATES_DIR
from hexzero.templates import (BASE_TEMPLATES, SCHEMA, TemplateError, TemplateStore, dumps_toml, flatten, schema,
                               unflatten)

REPO = Path(__file__).resolve().parents[1]
HERE = machine_id()
TINY = ["tensorboard=false", "game.board_size=4", "model.channels=8", "model.blocks=1",
        "mcts.num_simulations=8", "mcts.fast_simulations=4", "mcts.full_search_prob=1.0",
        "selfplay.games_per_iteration=4", "selfplay.concurrent_games=4", "selfplay.num_workers=0",
        "train.batch_size=8", "train.min_replay_size=4", "train.warmup_steps=1", "eval.every=0"]


# ----------------------------------------------------------------------------- schema / TOML
def test_schema_documents_every_config_value():
    keys = set(flatten(Config().to_dict()))
    assert keys == set(SCHEMA), (keys ^ set(SCHEMA))
    fields = schema()
    assert all(f["help"] and f["label"] for f in fields)
    assert {f["type"] for f in fields} <= {"int", "float", "bool", "choice", "str"}


def test_toml_writer_round_trips():
    values = Config().to_dict()
    values["train"]["lr"] = 1e-05
    values["run_name"] = 'name "with" quotes'
    data = {**values, "meta": {"description": "line\nbreak \\ and unicode é", "adaptive": True,
                               "wizard": {"goal": "strong", "hours": 2.5}}}
    back = tomllib.loads(dumps_toml(data, "header\nsecond line"))
    assert back == data
    assert config_from_dict(back).to_dict() == values


def test_base_templates_are_valid_and_described():
    store = TemplateStore(REPO)
    names = {t["name"]: t for t in store.list()}
    assert set(BASE_TEMPLATES) <= set(names)
    for name in BASE_TEMPLATES:
        t = names[name]
        assert "error" not in t and t["base"] and t["read_only"] and t["description"]
        load_config(BASE_TEMPLATES_DIR / f"{name}.toml")  # [meta] is ignored by the loader


def test_validation_rejects_settings_that_never_work():
    with pytest.raises(ValueError, match="never starts"):
        load_config(None, ["train.min_replay_size=5000", "train.replay_capacity=1000"])
    with pytest.raises(ValueError, match="device"):
        load_config(None, ["device=gpu"])
    with pytest.raises(ValueError, match="lr"):
        load_config(None, ["train.lr=0"])


# ----------------------------------------------------------------------------- store
def test_template_store_crud_and_protection(tmp_path):
    (tmp_path / "templates").mkdir()
    (tmp_path / "templates" / "hex7.toml").write_text('run_name = "shadow"\n')  # base templates win
    (tmp_path / "configs").mkdir()  # the folder name before 0.3
    (tmp_path / "configs" / "old.toml").write_text('run_name = "old"\n[game]\nboard_size = 5\n')
    store = TemplateStore(tmp_path)
    assert {t["name"] for t in store.list()} == {*BASE_TEMPLATES, "old"}
    assert store.read("hex7")["base"] and store.read("hex7")["path"] == "built-in: hex7.toml"
    assert store.read("old")["legacy"] and store.read("old")["read_only"]

    copy = store.copy("hex7", "mine")
    assert copy["values"]["run_name"] == "mine" and copy["copied_from"] == "hex7" and copy["adaptive"]
    assert not copy["base"] and not copy["read_only"]
    edited = store.set_values("mine", {"train.lr": 0.001, "eval.every": 3})
    assert edited["values"]["train"]["lr"] == 0.001 and edited["values"]["eval"]["every"] == 3
    assert store.update("mine", description="new text")["description"] == "new text"
    raw = store.update("mine", text='run_name = "mine"\n# comment kept\n[game]\nboard_size = 6\n')
    assert raw["values"]["game"]["board_size"] == 6 and "# comment kept" in raw["text"]

    for bad in ("", "../x", "a b", "-x", "x" * 41):
        with pytest.raises(TemplateError):
            store.create(bad, Config().to_dict())
    with pytest.raises(TemplateError) as exc:
        store.create("mine", Config().to_dict())
    assert exc.value.status == 409
    with pytest.raises(TemplateError):
        store.update("mine", text="[train]\nlr = -1\n")
    for name in ("hex7", "old"):
        with pytest.raises(TemplateError) as exc:
            store.update(name, description="x")
        assert exc.value.status == 403
    with pytest.raises(TemplateError):
        store.delete("hex7")
    with pytest.raises(TemplateError) as exc:
        store.delete("mine", in_use_by=["run-a"])
    assert exc.value.status == 409
    store.delete("mine")
    assert "mine" not in {t["name"] for t in store.list()}


# ----------------------------------------------------------------------------- learning
def _write_run(root: Path, name: str, overrides: list[str], rows: list[dict], state: str = "finished") -> None:
    cfg = load_config(None, [f"run_name={name}", *overrides])
    run = root / "runs" / name
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(cfg.to_dict()))
    (run / "status.json").write_text(json.dumps({"state": state, "selfplay_workers": 4, "machine": HERE}))
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _rows(n_iter: int, competent_at: int | None, it_seconds: float = 60.0, device: str = "cpu",
          step: float = 0.3) -> list[dict]:
    rows = []
    for i in range(n_iter):
        r = {"iteration": i, "selfplay/seconds": 40.0, "selfplay/nn_positions_per_sec": 8000.0,
             "selfplay/moves_per_sec": 80.0, "selfplay/avg_game_length": 22.0, "selfplay/samples": 700,
             "selfplay/first_player_winrate": 0.6, "train/seconds": step * 10, "train/steps": 10,
             "train/loss": 3.0, "iteration_seconds": it_seconds, "device": device, "machine": HERE,
             "selfplay/workers": 4}
        if (i + 1) % 2 == 0:
            r["eval/vs_best_score"] = 0.6
            r["eval/accepted"] = 1.0
            r["eval/vs_rollout_score"] = 1.0 if competent_at is not None and i >= competent_at else 0.5
        rows.append(r)
    return rows


def test_mann_whitney_exact_values():
    assert mann_whitney_p([1, 2, 3], [4, 5, 6]) == pytest.approx(0.05)
    assert mann_whitney_p([1], [2]) == pytest.approx(0.5)
    assert mann_whitney_p([4, 5, 6], [1, 2, 3]) == pytest.approx(1.0)
    assert mann_whitney_p([1, 2], [3, math.inf]) == pytest.approx(1 / 6)


@pytest.mark.parametrize("per_group,expected", [(3, "certain"), (2, "likely"), (1, "observation")])
def test_controlled_comparison_needs_strong_evidence(tmp_path, per_group, expected):
    for k in range(per_group):  # lr 0.001 is competent after 6 iterations, lr 0.002 after 14
        _write_run(tmp_path, f"fast{k}", ["train.lr=0.001"], _rows(20, 5 + (k % 2)))
        _write_run(tmp_path, f"slow{k}", ["train.lr=0.002"], _rows(20, 13 + (k % 2)))
    _write_run(tmp_path, "other-net", ["train.lr=0.001", "model.blocks=3"], _rows(20, 1))  # confounded: ignored
    k = build_knowledge([summarize_run(p) for p in sorted((tmp_path / "runs").iterdir())], HERE)
    ab = [i for i in k["insights"] if i["kind"] == "ab"]
    assert len(ab) == 1 and ab[0]["confidence"] == expected
    assert ab[0]["params"] == {"param": "train.lr", "better": 0.001, "worse": 0.002}
    template = Config().to_dict()
    assert changes_for(ab[0], template) == {"train.lr": 0.001}
    template["model"]["blocks"] = 3
    assert changes_for(ab[0], template) == {}  # evidence is about another network


def test_device_insight_and_speed_model(tmp_path):
    _write_run(tmp_path, "a", [], _rows(12, 3, device="cpu", step=0.30))
    _write_run(tmp_path, "b", [], _rows(12, 3, device="mps", step=0.05))
    k = build_knowledge([summarize_run(p) for p in sorted((tmp_path / "runs").iterdir())], HERE)
    dev = [i for i in k["insights"] if i["kind"] == "train-device"]
    assert dev and dev[0]["confidence"] == "certain" and dev[0]["params"]["device"] == "mps"
    template = Config().to_dict()
    template["device"] = "cpu"
    assert changes_for(dev[0], template) == {"device": "mps"}
    sp = k["speed"]
    assert sp["selfplay"]["source"] == "measured" and sp["train"]["mps"]["samples"] == 12
    assert sp["length_ratio"]["by_size"]["7"] == pytest.approx(22 / 49)
    est = advisor.estimate(template, {**k, "hardware": {}})
    assert est["total_s"] > 0 and est["confidence"] in ("measured", "partly measured")


def test_estimate_and_checks_flag_problems():
    knowledge = {**build_knowledge([], "here"), "hardware": {"cuda": False, "mps": False}}
    values = Config().to_dict()
    values["train"]["min_replay_size"] = 50_000
    values["train"]["replay_capacity"] = 60_000
    values["eval"]["games"] = 41
    values["game"]["board_size"] = 11
    checks = {c["id"]: c for c in advisor.check(values, knowledge)}
    assert {"min-replay", "eval-odd", "gpu"} <= set(checks)
    assert checks["eval-odd"]["fix"] == {"eval.games": 42}
    est = advisor.estimate(values, knowledge)
    assert est["confidence"] == "rough" and est["range_hours"][0] < est["total_hours"] < est["range_hours"][1]


@pytest.mark.parametrize("goal", ["test", "casual", "strong"])
@pytest.mark.parametrize("size", [5, 7, 9, 13])
def test_wizard_builds_valid_templates_within_budget(goal, size):
    knowledge = {**build_knowledge([], "here"), "hardware": {"cpus": 8, "mps": True, "cuda": False, "auto_workers": 6}}
    r = advisor.wizard({"goal": goal, "board_size": size, "hours": 3}, knowledge)
    validate(config_from_dict(r["values"]))
    assert r["values"]["game"]["board_size"] == size and r["why"] and r["notes"]
    assert r["values"]["train"]["min_replay_size"] <= r["values"]["train"]["replay_capacity"]
    if goal != "test" and r["values"]["train"]["iterations"] > {"casual": 10, "strong": 20}[goal]:
        assert r["estimate"]["total_hours"] <= 3 * 1.05  # the iterations were fitted to the budget


def test_wizard_applies_certain_findings(tmp_path):
    for k in range(3):
        _write_run(tmp_path, f"fast{k}", ["train.lr=0.001", "model.blocks=3", "model.channels=32",
                                          "mcts.num_simulations=96", "mcts.fast_simulations=19",
                                          "selfplay.games_per_iteration=96"], _rows(20, 5))
        _write_run(tmp_path, f"slow{k}", ["train.lr=0.002", "model.blocks=3", "model.channels=32",
                                          "mcts.num_simulations=96", "mcts.fast_simulations=19",
                                          "selfplay.games_per_iteration=96"], _rows(20, 14))
    knowledge = {**LearningEngine(tmp_path).knowledge(), "hardware": {"cpus": 8}}
    assert any(i["confidence"] == "certain" for i in knowledge["insights"])
    # the casual 7x7 profile uses the same 3x32 network, so the finding about the learning rate applies
    r = advisor.wizard({"goal": "casual", "board_size": 7, "hours": 1}, knowledge)
    assert any(item["changes"].get("train.lr") == 0.001 for item in r["learned"])
    assert r["values"]["train"]["lr"] == 0.001
    strong = advisor.wizard({"goal": "strong", "board_size": 7, "hours": 1}, knowledge)
    assert strong["values"]["train"]["lr"] == 0.002 and not strong["learned"]  # 5x48: no evidence


# ----------------------------------------------------------------------------- adaptation (GUI service)
def test_auto_adaptation_is_logged_once_and_revertible(tmp_path):
    pytest.importorskip("fastapi")
    from hexzero.gui.template_service import TemplateService
    from hexzero.gui.workspace import Workspace

    (tmp_path / "templates").mkdir()
    for k in range(3):
        _write_run(tmp_path, f"fast{k}", ["train.lr=0.001"], _rows(20, 5))
        _write_run(tmp_path, f"slow{k}", ["train.lr=0.002"], _rows(20, 14))
    svc = TemplateService(Workspace(tmp_path))
    svc.store.create("adaptive", Config().to_dict(), adaptive=True)
    svc.store.create("fixed", Config().to_dict(), adaptive=False)
    applied = svc.auto_adapt()
    assert [c["template"] for c in applied] == ["adaptive"] and applied[0]["after"] == {"train.lr": 0.001}
    assert svc.store.read("adaptive")["values"]["train"]["lr"] == 0.001
    assert svc.store.read("fixed")["values"]["train"]["lr"] == 0.002
    assert svc.auto_adapt() == []  # applied once only
    svc.revert(applied[0]["id"])
    assert svc.store.read("adaptive")["values"]["train"]["lr"] == 0.002
    assert svc.auto_adapt() == []  # a reverted change does not come back
    svc.learning.set_settings(auto_adapt=False)
    svc.store.create("adaptive2", Config().to_dict(), adaptive=True)
    assert svc.auto_adapt() == []
    listing = svc.list()["templates"]
    assert all("estimate" in t and "checks" in t for t in listing)
    assert any(c["severity"] == "learned" for c in next(t for t in listing if t["name"] == "fixed")["checks"])


# ----------------------------------------------------------------------------- pipeline
def test_divergence_is_recovered_by_lowering_the_learning_rate(tmp_path):
    from hexzero.trainer import NonFiniteLoss

    cfg = load_config(None, [f"runs_dir={tmp_path.as_posix()}", "run_name=div", "train.iterations=3",
                             "train.lr=0.004", *TINY])
    pipe = AlphaZeroPipeline(cfg, template="tiny")
    original, calls = pipe.trainer.train, []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise NonFiniteLoss("loss is nan")
        return original(*args, **kwargs)

    pipe.trainer.train = flaky
    pipe.run()
    run = tmp_path / "div"
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and rows[1].get("train/diverged") == 1.0 and rows[1]["train/lr_after_recovery"] == 0.002
    assert "train/loss" in rows[2] and rows[2]["device"] and rows[2]["machine"]
    assert json.loads((run / "config.json").read_text())["train"]["lr"] == 0.002
    assert json.loads((run / TEMPLATE_FILE).read_text())["template"] == "tiny"
    insight = [i for i in build_knowledge([summarize_run(run)], "x")["insights"] if i["kind"] == "divergence"]
    assert insight and insight[0]["confidence"] == "certain" and insight[0]["params"]["max_lr"] == 0.002


def test_cli_train_with_template_records_its_origin(tmp_path, monkeypatch):
    from hexzero.cli import main

    (tmp_path / "templates").mkdir()
    values = load_config(None, ["run_name=clitpl", "train.iterations=1", *TINY]).to_dict()
    (tmp_path / "templates" / "clitpl.toml").write_text(dumps_toml(values))
    monkeypatch.chdir(tmp_path)
    main(["train", "--template", "clitpl"])
    assert json.loads((tmp_path / "runs" / "clitpl" / TEMPLATE_FILE).read_text())["template"] == "clitpl"
    with pytest.raises(SystemExit):
        main(["train", "--template", "missing"])


def test_flatten_unflatten_inverse():
    d = dataclasses.asdict(Config())
    assert unflatten(flatten(d)) == d
