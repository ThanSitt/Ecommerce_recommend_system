"""Core recommendation service.

Run locally from the repo root:
    uvicorn core.api.main:app --port 8000 --reload
"""

from __future__ import annotations

import logging

from fastapi import FastAPI

from core.api.routes import events, recommendations, stores

# Without this, Python drops info-level lines from our code (only uvicorn's own show).
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Recommendation core")
app.include_router(events.router)
app.include_router(recommendations.router)
app.include_router(stores.router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
