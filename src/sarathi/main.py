"""FastAPI application factory."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from sarathi import __version__
from sarathi.api.routes import ai, analytics, chat, devtools, governance, health, knowledge, whatsapp
from sarathi.container import Container
from sarathi.core.config import get_settings
from sarathi.core.logging import configure_logging, correlation_id
from sarathi.llm.http import close_http_client


def create_app(container: Container | None = None) -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    if problems := settings.validate_for_production():
        raise RuntimeError("Refusing to start in production:\n - " + "\n - ".join(problems))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = container or Container(settings)
        await app.state.container.startup()
        yield
        await close_http_client()

    app = FastAPI(
        title="PCMC Sarathi AI",
        version=__version__,
        description="AI engine for the WhatsApp based citizen engagement & service delivery platform of "
                    "Pimpri Chinchwad Municipal Corporation.",
        lifespan=lifespan,
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None if settings.is_production else "/redoc",
    )
    app.add_middleware(CORSMiddleware, allow_origins=[] if settings.is_production else ["*"],
                       allow_methods=["GET", "POST", "PATCH"], allow_headers=["*"])

    @app.middleware("http")
    async def correlation_middleware(request: Request, call_next):
        cid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        correlation_id.set(cid)
        response = await call_next(request)
        response.headers["X-Request-ID"] = cid
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    for module in (health, whatsapp, chat, knowledge, ai, analytics, governance):
        app.include_router(module.router)
    if not settings.is_production:  # local WhatsApp simulator - never exposed in production
        app.include_router(devtools.router)
    return app


def run() -> None:
    import uvicorn

    uvicorn.run("sarathi.main:create_app", factory=True, host="0.0.0.0", port=8000)  # noqa: S104
