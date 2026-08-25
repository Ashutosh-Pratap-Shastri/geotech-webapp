"""
Backend web server for the geotech-reliability web app.

Wraps the tested geotech_reliability Python package behind a small HTTP
API, so the frontend (a plain HTML/JS page) can run real Monte Carlo /
FORM reliability calculations without the user needing to write any
Python themselves.

Run with:
    uvicorn main:app --reload

Then open http://127.0.0.1:8000 in a browser.
"""

from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from geotech_reliability.core.distributions import RandomVariable
from geotech_reliability.core.monte_carlo import run_monte_carlo
from geotech_reliability.core.form import run_form
from geotech_reliability.limit_states.slope_bishop import SliceGeometry, SlopeBishopLimitState

app = FastAPI(title="geotech-reliability web app")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SlopeInput(BaseModel):
    height: float = Field(10.0, gt=0, description="Slope height, m")
    angle_deg: float = Field(30.0, gt=0, lt=90, description="Slope angle, degrees")
    n_slices: int = Field(40, ge=5, le=200)

    gamma_mean: float = Field(19.0, gt=0, description="Unit weight mean, kN/m3")
    gamma_cov: float = Field(0.05, ge=0, le=1)

    c_mean: float = Field(5.0, ge=0, description="Cohesion mean, kPa")
    c_cov: float = Field(0.3, ge=0, le=1)

    phi_mean: float = Field(25.0, gt=0, lt=60, description="Friction angle mean, degrees")
    phi_cov: float = Field(0.1, ge=0, le=1)

    kh: float = Field(0.0, ge=0, le=0.5, description="Horizontal seismic coefficient")
    ru: float = Field(0.0, ge=0, le=0.9, description="Pore pressure ratio")

    n_samples: int = Field(100_000, ge=1_000, le=1_000_000)
    seed: int = Field(1)


class SlopeResult(BaseModel):
    method: str
    pf: float
    beta: float | None
    mean_fos: float | None = None
    converged: bool | None = None


class SlopeResponse(BaseModel):
    monte_carlo: SlopeResult
    form: SlopeResult


def build_limit_state(inp: SlopeInput) -> SlopeBishopLimitState:
    n = inp.n_slices
    # A simple, generic slip-surface approximation: base angle sweeps from
    # a shallow toe angle up to the slope angle, height varies parabolically
    # across the surface. This is a reasonable generic surface for a
    # demonstration tool; a production tool would let the user define
    # geometry more precisely or search for the critical surface.
    height_profile = inp.height * np.sin(np.linspace(0.15, 1.0, n))
    alpha = np.linspace(np.radians(-5), np.radians(inp.angle_deg), n)
    width = np.full(n, max(inp.height / n, 0.1))

    slices = SliceGeometry(
        width=width,
        height=height_profile,
        alpha=alpha,
        u=np.zeros(n),
    )

    gamma = RandomVariable("gamma", mean=inp.gamma_mean, cov=inp.gamma_cov, dist="normal")
    c = RandomVariable("c", mean=inp.c_mean, cov=inp.c_cov, dist="lognormal") if inp.c_mean > 0 else RandomVariable("c", mean=0.0, cov=0.0, dist="deterministic")
    phi = RandomVariable("phi_deg", mean=inp.phi_mean, cov=inp.phi_cov, dist="normal")

    return SlopeBishopLimitState(
        slices=slices, gamma_rv=gamma, c_rv=c, phi_rv=phi, kh=inp.kh, ru=inp.ru
    )


@app.post("/api/slope-reliability", response_model=SlopeResponse)
def slope_reliability(inp: SlopeInput) -> SlopeResponse:
    try:
        limit_state = build_limit_state(inp)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid input: {e}")

    mc = run_monte_carlo(limit_state, n=inp.n_samples, seed=inp.seed)
    mean_fos = float(mc.mean_g + 1.0)

    try:
        form_result = run_form(limit_state)
        form_out = SlopeResult(
            method="FORM",
            pf=form_result.pf,
            beta=form_result.beta,
            converged=form_result.converged,
        )
    except Exception:
        form_out = SlopeResult(method="FORM", pf=float("nan"), beta=None, converged=False)

    mc_out = SlopeResult(
        method="Monte Carlo",
        pf=mc.pf,
        beta=mc.beta,
        mean_fos=mean_fos,
    )

    return SlopeResponse(monte_carlo=mc_out, form=form_out)


@app.get("/api/health")
def health():
    return {"status": "ok"}


# Serve the frontend static files (index.html, etc.) at the root path.
app.mount("/", StaticFiles(directory="../frontend", html=True), name="frontend")
