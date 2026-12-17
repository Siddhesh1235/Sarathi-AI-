"""Dashboard data APIs (RFP 5.4.14): interaction, grievance, survey, AI usage, predictive insights."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from sarathi.api.deps import get_container
from sarathi.container import Container
from sarathi.core.security import Principal, require

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])
Days = Query(30, ge=1, le=365)


@router.get("/interactions")
async def interactions(days: int = Days, c: Container = Depends(get_container),
                       _: Principal = Depends(require("analytics:read"))):
    return c.analytics.interaction_dashboard(days)


@router.get("/grievances")
async def grievances(days: int = Days, c: Container = Depends(get_container),
                     _: Principal = Depends(require("analytics:read"))):
    return c.analytics.grievance_dashboard(days)


@router.get("/grievances/forecast")
async def forecast(by: str = Query("category", pattern="^(category|ward|department)$"),
                   horizon: int = Query(7, ge=1, le=30), c: Container = Depends(get_container),
                   _: Principal = Depends(require("analytics:read"))):
    return c.analytics.grievance_forecast(horizon=horizon, by=by)


@router.get("/grievances/sla-risk")
async def sla_risk(limit: int = Query(50, ge=1, le=500), c: Container = Depends(get_container),
                   _: Principal = Depends(require("analytics:read"))):
    return c.analytics.sla_breach_risk(limit)


@router.get("/grievances/hotspots")
async def hotspots(days: int = Days, category: str | None = None, cell_m: float = Query(500, ge=100, le=5000),
                   c: Container = Depends(get_container), _: Principal = Depends(require("analytics:read"))):
    return c.analytics.hotspots(days, category, cell_m)


@router.get("/surveys")
async def surveys(survey_id: str | None = None, days: int = Query(90, ge=1, le=730),
                  c: Container = Depends(get_container), _: Principal = Depends(require("analytics:read"))):
    return c.analytics.survey_analytics(survey_id, days)


@router.get("/surveys/{survey_id}/insights")
async def survey_insights(survey_id: str, c: Container = Depends(get_container),
                          _: Principal = Depends(require("analytics:read"))):
    return await c.analytics.survey_ai_insights(survey_id)


@router.get("/ai-usage")
async def ai_usage(days: int = Days, c: Container = Depends(get_container),
                   _: Principal = Depends(require("analytics:read"))):
    return c.audit.usage_summary(days)


@router.get("/recommendations")
async def recommendations(intent: str, c: Container = Depends(get_container),
                          _: Principal = Depends(require("analytics:read"))):
    return {"intent": intent, "recommended": c.analytics.recommend_next(intent)}
