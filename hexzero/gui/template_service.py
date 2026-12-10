"""Templates with estimates and checks, the learning engine and automatic adaptation."""
from __future__ import annotations

import threading
from typing import Any

from .. import advisor
from ..config import config_from_dict, validate
from ..learning import LearningEngine, changes_for
from ..templates import TemplateError, TemplateStore, flatten, schema
from .common import ServiceError, jsonable
from .workspace import Workspace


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
        return jsonable({"templates": items, "adapted_now": adapted})

    def get(self, name: str) -> dict:
        knowledge = self.knowledge()
        tpl = self._wrap(self.store.read, name)
        return jsonable(self._enrich(tpl, knowledge, self.ws.templates_in_use(), self.learning.changes()))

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
        return jsonable({"estimate": est, "checks": advisor.check(cfg.to_dict(), knowledge, est)})

    def wizard(self, answers: dict) -> dict:
        try:
            return jsonable(advisor.wizard(answers, self.knowledge()))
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
        return jsonable({**knowledge, "settings": self.learning.settings(),
                          "changes": self.learning.changes()[::-1], "adapted_now": adapted})

    def set_settings(self, auto_adapt: bool) -> dict:
        return self.learning.set_settings(auto_adapt=bool(auto_adapt))
