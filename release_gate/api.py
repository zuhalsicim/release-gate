# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The HTTP API, and the built frontend served as static files."""

import logging
import logging.config
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from release_gate.compare import ComparisonError, compare
from release_gate.data import DataError, Variant, load_variants
from release_gate.gate import GateResult, Policy, decide
from release_gate.observability import LOGGING_CONFIG, Metrics, ObservabilityMiddleware
from release_gate.releases import ReleaseError, ReleaseStore, StorageError
from release_gate.stats import wilson_interval

ROOT = Path(__file__).resolve().parent.parent
# The unquantised model, the one the benchmark compares every precision with.
FIRST_RELEASE = "f16"

logger = logging.getLogger(__name__)


class PolicyIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_accuracy_loss_points: float = Field(ge=0, le=100, description="Largest accepted accuracy loss, in points.")
    min_speedup: float = Field(gt=0, description="Smallest accepted ratio of candidate to baseline tokens per second.")
    max_peak_memory_gb: float = Field(gt=0, description="Largest accepted peak memory of the candidate, in GB.")
    significance_level: float = Field(
        gt=0, lt=1, description="Level below which the sign test counts as a shown difference."
    )

    def to_policy(self) -> Policy:
        return Policy(**self.model_dump())


class GateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate: str
    baseline: str | None = Field(default=None, description="Defaults to the current release.")
    policy: PolicyIn


class PromoteIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variant: str
    policy: PolicyIn
    override_reason: str | None = Field(default=None, max_length=500)


class CandidateOut(BaseModel):
    name: str
    file_size_bytes: int
    peak_memory_bytes: int
    tokens_per_second: float
    seconds_per_question: float
    speed_run_questions: int
    correct: int
    total: int
    accuracy: float
    accuracy_low: float
    accuracy_high: float


class AnswerOut(BaseModel):
    sql: str
    correct: bool
    note: str


class LostQuestionOut(BaseModel):
    index: int
    db_id: str
    baseline: AnswerOut
    candidate: AnswerOut


class ComparisonOut(BaseModel):
    baseline: str
    candidate: str
    total: int
    lost: int
    gained: int
    net_change_points: float
    p_value: float
    significance_level: float
    detectable_net_loss: int | None
    detectable_net_loss_points: float | None
    loss_ci_low_points: float
    loss_ci_high_points: float
    lost_questions: list[LostQuestionOut]


class CheckOut(BaseModel):
    name: Literal["accuracy", "speed", "memory"]
    decision: Literal["ship", "hold", "cannot tell"]
    reason: str


class GateOut(BaseModel):
    baseline: str
    candidate: str
    decision: Literal["ship", "hold", "cannot tell"]
    non_inferiority: Literal["non-inferior", "inferior", "inconclusive"]
    reasons: list[str]
    checks: list[CheckOut]


class ReleaseOut(BaseModel):
    id: int
    action: Literal["initial", "promote", "rollback"]
    variant: str
    at: str
    promoted_by: str
    decision: str | None
    baseline: str | None
    reasons: list[str]
    override_reason: str | None


class ReleasesOut(BaseModel):
    current: ReleaseOut
    previous: ReleaseOut | None
    history: list[ReleaseOut]


class HealthOut(BaseModel):
    status: Literal["ok"]
    variants: int
    current_release: str


class ReadyOut(BaseModel):
    status: Literal["ready", "not ready"]
    problems: list[str]


def _describe_errors(errors: Any) -> str:
    parts = []
    for error in errors:
        location = ".".join(str(part) for part in error["loc"] if part not in ("body", "query"))
        parts.append(f"{location}: {error['msg']}" if location else error["msg"])
    return "; ".join(parts)


def create_app(
    data_dir: Path | None = None,
    state_file: Path | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    logging.config.dictConfig(LOGGING_CONFIG)
    data_dir = data_dir or Path(os.environ.get("RELEASE_GATE_DATA", ROOT / "data"))
    state_file = state_file or Path(os.environ.get("RELEASE_GATE_STATE", ROOT / "state" / "releases.json"))
    if static_dir is None:
        static_dir = Path(os.environ.get("RELEASE_GATE_STATIC", ROOT / "frontend" / "dist"))

    try:
        variants = load_variants(data_dir)
        store = ReleaseStore(state_file, FIRST_RELEASE)
    except (DataError, StorageError) as error:
        logger.error(
            "startup failed", extra={"error": str(error), "data_dir": str(data_dir), "state_file": str(state_file)}
        )
        raise
    metrics = Metrics()

    app = FastAPI(title="release-gate", version="1.1.1")
    app.add_middleware(ObservabilityMiddleware, metrics=metrics)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": _describe_errors(exc.errors())})

    @app.exception_handler(StorageError)
    async def storage_error(_: Request, exc: StorageError) -> JSONResponse:
        logger.error("release history unavailable", extra={"error": str(exc), "state_file": str(state_file)})
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    def variant(name: str) -> Variant:
        if name not in variants:
            known = ", ".join(variants)
            raise HTTPException(status_code=404, detail=f"unknown variant '{name}'; known variants: {known}")
        return variants[name]

    def run_gate(baseline_name: str, candidate_name: str, policy: Policy) -> GateResult:
        baseline, candidate = variant(baseline_name), variant(candidate_name)
        try:
            comparison = compare(baseline, candidate, policy.significance_level)
        except ComparisonError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return decide(baseline, candidate, comparison, policy)

    def gate_out(result: GateResult) -> GateOut:
        return GateOut(
            baseline=result.baseline,
            candidate=result.candidate,
            decision=result.decision,
            non_inferiority=result.non_inferiority.decision,
            reasons=result.reasons,
            checks=[CheckOut(name=c.name, decision=c.decision, reason=c.reason) for c in result.checks],
        )

    @app.get("/healthz")
    def healthz() -> HealthOut:
        return HealthOut(status="ok", variants=len(variants), current_release=store.current_variant())

    @app.get("/readyz", responses={503: {"model": ReadyOut, "description": "A promotion or rollback would fail."}})
    def readyz(response: Response) -> ReadyOut:
        problems = store.problems()
        if problems:
            response.status_code = 503
            return ReadyOut(status="not ready", problems=problems)
        return ReadyOut(status="ready", problems=[])

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/api/candidates")
    def candidates() -> list[CandidateOut]:
        answer = []
        for v in variants.values():
            low, high = wilson_interval(v.correct, v.total)
            answer.append(
                CandidateOut(
                    name=v.name,
                    file_size_bytes=v.file_size_bytes,
                    peak_memory_bytes=v.peak_memory_bytes,
                    tokens_per_second=v.tokens_per_second,
                    seconds_per_question=v.seconds_per_question,
                    speed_run_questions=v.speed_run_questions,
                    correct=v.correct,
                    total=v.total,
                    accuracy=v.correct / v.total,
                    accuracy_low=low,
                    accuracy_high=high,
                )
            )
        return answer

    @app.get("/api/compare")
    def comparison(
        baseline: Annotated[str, Query(min_length=1)],
        candidate: Annotated[str, Query(min_length=1)],
        level: Annotated[float, Query(gt=0, lt=1)] = 0.05,
    ) -> ComparisonOut:
        try:
            c = compare(variant(baseline), variant(candidate), level)
        except ComparisonError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return ComparisonOut(
            baseline=c.baseline,
            candidate=c.candidate,
            total=c.total,
            lost=c.lost,
            gained=c.gained,
            net_change_points=-c.net_loss_points,
            p_value=c.p_value,
            significance_level=level,
            detectable_net_loss=c.detectable_net_loss,
            detectable_net_loss_points=c.detectable_net_loss_points,
            loss_ci_low_points=c.loss_ci_low_points,
            loss_ci_high_points=c.loss_ci_high_points,
            lost_questions=[
                LostQuestionOut(
                    index=q.index,
                    db_id=q.db_id,
                    baseline=AnswerOut(sql=q.baseline.sql, correct=q.baseline.correct, note=q.baseline.note),
                    candidate=AnswerOut(sql=q.candidate.sql, correct=q.candidate.correct, note=q.candidate.note),
                )
                for q in c.lost_questions
            ],
        )

    @app.post("/api/gate")
    def gate(body: GateIn) -> GateOut:
        baseline = body.baseline or store.current_variant()
        return gate_out(run_gate(baseline, body.candidate, body.policy.to_policy()))

    @app.get("/api/releases")
    def releases() -> ReleasesOut:
        return ReleasesOut.model_validate(store.view())

    @app.post("/api/releases/promote")
    def promote(body: PromoteIn) -> ReleasesOut:
        current = store.current_variant()
        if body.variant == current:
            variant(body.variant)
            raise HTTPException(status_code=409, detail=f"{body.variant} is already the current release")
        result = run_gate(current, body.variant, body.policy.to_policy())
        try:
            view = store.promote(
                body.variant,
                baseline=current,
                decision=result.decision,
                reasons=result.reasons,
                override_reason=body.override_reason,
            )
        except ReleaseError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return ReleasesOut.model_validate(view)

    @app.post("/api/releases/rollback")
    def rollback() -> ReleasesOut:
        try:
            return ReleasesOut.model_validate(store.rollback())
        except ReleaseError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    if static_dir.is_dir():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")

    return app
