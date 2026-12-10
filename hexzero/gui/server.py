"""FastAPI application of the HexAlphaZero GUI: REST API, WebSocket live updates and the frontend.

The window, browser and server modes that host this application are in :mod:`hexzero.gui.app`.
"""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .. import __version__
from .analysis import Analyzer
from .common import ServiceError, available_devices
from .jobs import JobManager
from .live import LiveHub
from ..learning import LEARNING_DIR
from ..templates import TEMPLATES_DIR
from .template_service import TemplateService
from .training import TrainingManager
from .workspace import Workspace, opening_statistics

STATIC_DIR = Path(__file__).parent / "static"
# AGPL-3.0 section 13: users of the GUI over a network are offered the source code. A modified version
# that is offered over a network must point this to its own source code.
SOURCE_URL = "https://github.com/AVAtric/HexAlphaZero"


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # an outdated page must fail loudly, not train defaults
    template: str | None = None          # template name (see /api/templates)
    run_name: str
    resume: bool = False
    overrides: list[str] = Field(default_factory=list)


class TemplateCreate(BaseModel):
    name: str
    values: dict[str, Any]
    description: str = ""
    adaptive: bool = True
    wizard: dict[str, Any] | None = None


class TemplateUpdate(BaseModel):
    values: dict[str, Any] | None = None
    text: str | None = None              # raw TOML from the text editor
    description: str | None = None
    adaptive: bool | None = None


class TemplateCopy(BaseModel):
    new_name: str


class TemplateApply(BaseModel):
    changes: dict[str, Any]
    reason: str = ""
    insight: str | None = None


class ValuesRequest(BaseModel):
    values: dict[str, Any]


class WizardRequest(BaseModel):
    goal: str = "casual"
    board_size: int = Field(default=7, ge=3, le=19)
    hours: float = Field(default=2.0, gt=0, le=1440)
    device: str = "auto"
    name: str | None = None
    description: str | None = None


class LearningSettings(BaseModel):
    auto_adapt: bool


class StopRequest(BaseModel):
    force: bool = False


class DeviceRequest(BaseModel):
    device: str


class AnalyseRequest(BaseModel):
    player: str                       # checkpoint path, "rollout" or "random"
    size: int = Field(ge=2, le=26)
    moves: list[int] = Field(default_factory=list)
    board: list[int] | None = None    # alternatively a free position (flat, size*size) ...
    to_play: int | None = None        # ... with the side to move (+1 / -1)
    simulations: int = Field(default=200, ge=0, le=20000)
    seed: int | None = None
    detail: bool = False              # add trace, candidate lines and tree size (control room)


class MatchRequest(BaseModel):
    a: str
    b: str
    size: int = Field(ge=2, le=26)
    games: int = Field(default=20, ge=1, le=2000)
    sims_a: int = Field(default=100, ge=0, le=20000)
    sims_b: int = Field(default=100, ge=0, le=20000)
    opening_moves: int = Field(default=2, ge=0, le=20)
    seed: int = 0


class TournamentRequest(BaseModel):
    players: list[str]
    size: int = Field(ge=2, le=26)
    games_per_pair: int = Field(default=10, ge=2, le=1000)
    sims: int = Field(default=100, ge=1, le=20000)
    opening_moves: int = Field(default=2, ge=0, le=20)
    seed: int = 0


class SaveGameRequest(BaseModel):
    title: str = "Game"
    size: int = Field(ge=2, le=26)
    moves: list[int]
    winner: int = 0
    players: list[str] = Field(default_factory=lambda: ["X", "O"])


def create_app(root: Path) -> FastAPI:
    ws = Workspace(root)
    training = TrainingManager(ws)
    analyzer = Analyzer(ws)
    jobs = JobManager(ws, analyzer)
    templates = TemplateService(ws)
    app = FastAPI(title="HexAlphaZero", version=__version__)
    hub = LiveHub(ws.root, ws.runs_dir, ws.root / TEMPLATES_DIR, ws.root / LEARNING_DIR,
                  lambda: json.dumps([(j["id"], j["state"], j["progress"], j["message"]) for j in jobs.list()],
                                     default=str))
    app.state.hub = hub

    @app.middleware("http")
    async def _no_stale_frontend(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/"):  # ES modules must not mix versions after an update
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.websocket("/ws")
    async def live(socket: WebSocket):
        # Only pages served by this server may connect (a foreign web page could otherwise listen in).
        origin = socket.headers.get("origin")
        if origin and urlsplit(origin).netloc != socket.headers.get("host"):
            await socket.close(code=1008)
            return
        await hub.handle(socket)

    @app.exception_handler(ServiceError)
    async def _service_error(_: Request, exc: ServiceError):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    # ------------------------------------------------------------ overview
    @app.get("/api/info")
    def info():
        import torch
        return {"version": __version__, "root": str(ws.root), "torch": torch.__version__,
                "source": SOURCE_URL, "license": "AGPL-3.0-only or commercial license (see LICENSING.md)",
                "cuda": torch.cuda.is_available(),
                "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
                "devices": available_devices(), "analysis_device": analyzer.device}

    @app.post("/api/settings/device")
    def set_analysis_device(req: DeviceRequest):
        return analyzer.set_device(req.device)

    # ------------------------------------------------------------ templates
    @app.get("/api/templates")
    def template_list():
        return templates.list()

    @app.get("/api/templates/schema")
    def template_schema():
        return templates.schema()

    @app.post("/api/templates/evaluate")
    def template_evaluate(req: ValuesRequest):
        return templates.evaluate(req.values)

    @app.post("/api/templates/wizard")
    def template_wizard(req: WizardRequest):
        return templates.wizard(req.model_dump())

    @app.get("/api/templates/{name}")
    def template_get(name: str):
        return templates.get(name)

    @app.post("/api/templates")
    def template_create(req: TemplateCreate):
        return templates.create(req.name.strip(), req.values, req.description, req.adaptive, req.wizard)

    @app.put("/api/templates/{name}")
    def template_update(name: str, req: TemplateUpdate):
        return templates.update(name, req.values, req.description, req.adaptive, req.text)

    @app.post("/api/templates/{name}/copy")
    def template_copy(name: str, req: TemplateCopy):
        return templates.copy(name, req.new_name.strip())

    @app.delete("/api/templates/{name}")
    def template_delete(name: str):
        return templates.delete(name)

    @app.post("/api/templates/{name}/apply")
    def template_apply(name: str, req: TemplateApply):
        return templates.apply(name, req.changes, req.reason, "manual", req.insight)

    # ------------------------------------------------------------ learning
    @app.get("/api/learning")
    def learning():
        return templates.learning_state()

    @app.post("/api/learning/settings")
    def learning_settings(req: LearningSettings):
        return templates.set_settings(req.auto_adapt)

    @app.post("/api/learning/revert/{change_id}")
    def learning_revert(change_id: str):
        return templates.revert(change_id)

    @app.get("/api/runs")
    def runs():
        return ws.runs()

    @app.get("/api/runs/{name}")
    def run_detail(name: str):
        return {**ws.run_detail(name), "pending_device": training.pending_device.get(name)}

    @app.get("/api/runs/{name}/log")
    def run_log(name: str, lines: int = 200):
        return {"lines": ws.run_log(name, min(max(lines, 10), 2000))}

    @app.get("/api/runs/{name}/openings")
    def run_openings(name: str, last: int = 0):
        return opening_statistics(ws, name, last)

    @app.get("/api/checkpoints")
    def checkpoints():
        return ws.checkpoints()

    # ------------------------------------------------------------ training
    @app.post("/api/train/start")
    def train_start(req: TrainRequest):
        return training.start(req.template, req.run_name.strip(), req.resume, req.overrides)

    @app.post("/api/train/{name}/stop")
    def train_stop(name: str, req: StopRequest):
        return training.stop(name, req.force)

    @app.post("/api/train/{name}/device")
    def train_device(name: str, req: DeviceRequest):
        return training.switch_device(name, req.device)

    @app.get("/api/train/processes")
    def train_processes():
        return training.processes()

    # ------------------------------------------------------------ play / analysis
    @app.post("/api/analyse")
    def analyse(req: AnalyseRequest):
        return analyzer.analyse(req.player, req.size, req.moves, req.simulations, req.seed, req.board, req.to_play,
                                req.detail)

    # ------------------------------------------------------------ games
    @app.get("/api/games")
    def games():
        return ws.library()

    @app.get("/api/games/file")
    def game_file(path: str):
        return ws.load_games(path)

    @app.post("/api/games/save")
    def game_save(req: SaveGameRequest):
        path = ws.save_games("play", req.title, req.size,
                             [{"moves": req.moves, "winner": req.winner, "players": req.players, "opening": 0}])
        return {"path": path}

    # ------------------------------------------------------------ jobs
    @app.post("/api/jobs/match")
    def job_match(req: MatchRequest):
        return jobs.start_match(req.a, req.b, req.games, req.sims_a, req.sims_b, req.size,
                                req.opening_moves, req.seed)

    @app.post("/api/jobs/tournament")
    def job_tournament(req: TournamentRequest):
        return jobs.start_tournament(req.players, req.games_per_pair, req.sims, req.size,
                                     req.opening_moves, req.seed)

    @app.get("/api/jobs")
    def job_list():
        return jobs.list()

    @app.get("/api/jobs/{job_id}")
    def job_get(job_id: str):
        return jobs.get(job_id)

    @app.post("/api/jobs/{job_id}/stop")
    def job_stop(job_id: str):
        return jobs.stop(job_id)

    # ------------------------------------------------------------ frontend
    @app.get("/api/{rest:path}")
    def api_404(rest: str):
        raise HTTPException(404, f"unknown endpoint /api/{rest}")

    @app.middleware("http")
    async def _no_cache_static(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"  # always pick up updated frontend files
        return response

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():  # browsers request it at the root regardless of the <link> tags
        return FileResponse(STATIC_DIR / "img" / "fav.ico", media_type="image/x-icon")

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    return app
