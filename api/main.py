"""TalentHub recommender API (FastAPI).

Run locally:  uvicorn api.main:app --reload
Docs page:    http://127.0.0.1:8000/docs      Consultant page: http://127.0.0.1:8000/

Cache: in memory, keyed by (model version, data version, candidate id, k), with a TTL.
The versions come from the saved model, so a new model or new data can never be answered
from an old cache entry. Every request is logged with latency and cache HIT/MISS.
"""
import hashlib
import hmac
import logging
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import List, Literal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, Header, HTTPException, Path as PathParam, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from model_store import data_version, load_model

CACHE_TTL = float(os.getenv("CACHE_TTL_SECONDS", "300"))
CACHE_MAX = int(os.getenv("CACHE_MAX_ENTRIES", "1000"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))

# ---------------------------------------------------------------- logging
logger = logging.getLogger("talenthub.api")
if not logger.handlers:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    sh = logging.StreamHandler(); sh.setFormatter(fmt); logger.addHandler(sh)
    try:
        (ROOT / "logs").mkdir(exist_ok=True)
        fh = logging.FileHandler(ROOT / "logs" / "api.log"); fh.setFormatter(fmt); logger.addHandler(fh)
    except OSError:
        pass
    logger.setLevel(logging.INFO)
    logger.propagate = False


# ---------------------------------------------------------------- cache
class TTLCache:
    """Small in-memory cache: entries expire after ttl seconds, oldest entry is dropped when full."""

    def __init__(self, ttl, maxsize, clock=time.monotonic):
        self.ttl, self.maxsize, self.clock = ttl, maxsize, clock
        self.data = OrderedDict(); self.hits = 0; self.misses = 0

    def get(self, key):
        item = self.data.get(key)
        if item is not None and self.clock() - item[0] <= self.ttl:
            self.hits += 1
            return item[1]
        if item is not None:
            del self.data[key]                       # expired
        self.misses += 1
        return None

    def set(self, key, value):
        self.data[key] = (self.clock(), value); self.data.move_to_end(key)
        while len(self.data) > self.maxsize:
            self.data.popitem(last=False)

    def clear(self):
        self.data.clear()

    def stats(self):
        return {"size": len(self.data), "hits": self.hits, "misses": self.misses,
                "ttl_seconds": self.ttl, "max_entries": self.maxsize}


# ---------------------------------------------------------------- model state
class State:
    def load(self):
        self.model, self.meta = load_model(MODEL_DIR)
        self.model_version = hashlib.sha256((MODEL_DIR / self.meta["model_file"]).read_bytes()).hexdigest()[:12]
        self.data_version = self.meta["data_version"]["id"]
        self.data_matches_model = data_version(DATA_DIR)["id"] == self.data_version
        self.known_ids = set(self.model.cands)
        self.roles = self.model.roles_df.set_index("role_id")
        self.locations = sorted(set(self.model.cdf.location) | set(self.model.roles_df.location))
        vocab = set()
        for s in self.model.roles_df.required_skills:
            vocab |= set(str(s).split("|"))
        self.skill_vocab = vocab
        self.started = time.time()
        if not self.data_matches_model:
            logger.warning("data files differ from the data version the model was trained on (%s)", self.data_version)
        logger.info("loaded model %s (data version %s, %d candidates, %d roles)", self.model_version,
                    self.data_version, len(self.known_ids), len(self.roles))


state = State()
cache = TTLCache(CACHE_TTL, CACHE_MAX)
app = FastAPI(title="TalentHub Job Recommender", version="1.0",
              description="Ranked open roles for a candidate id or a new profile. Sample data only.")


state.load()          # load the saved model once, when the server starts


# ---------------------------------------------------------------- schemas
class Profile(BaseModel):
    skills: List[str] = Field(..., min_length=1, max_length=30, description="e.g. ['python', 'sql']")
    location: str = Field(..., min_length=2, max_length=40)
    seniority: Literal["junior", "mid", "senior", "lead"]
    k: int = Field(5, ge=1, le=50)

    @field_validator("skills")
    @classmethod
    def _clean(cls, v):
        v = [s.strip().lower() for s in v if s and s.strip()]
        if not v:
            raise ValueError("give at least one skill")
        if any(len(s) > 40 for s in v):
            raise ValueError("each skill must be at most 40 characters")
        return v


def _items(recs):
    out = []
    for rank, r in enumerate(recs, 1):
        role = state.roles.loc[r["role_id"]]
        out.append({"rank": rank, "role_id": r["role_id"], "title": role["title"], "location": role["location"],
                    "seniority": role["seniority"], "required_skills": str(role["required_skills"]).split("|"),
                    "score": round(r["score"], 3),
                    "why": {"collaborative": round(r["collaborative"], 3), "skill_overlap": round(r["skill_overlap"], 3),
                            "location_match": r["location_match"], "seniority_match": r["seniority_match"]}})
    return out


def _safe(text):
    """Escape control characters so a crafted URL cannot forge extra log lines."""
    return text.encode("unicode_escape").decode("ascii")


def _error(status, code, message, hint=None, **extra):
    body = {"error": code, "message": message}
    if hint:
        body["hint"] = hint
    body.update(extra)
    return JSONResponse(status_code=status, content=body)


# ---------------------------------------------------------------- error handlers
@app.exception_handler(RequestValidationError)
async def _validation(request: Request, exc: RequestValidationError):
    problems = [{"field": ".".join(str(p) for p in e["loc"] if p not in ("body", "query", "path")) or str(e["loc"][-1]),
                 "message": e["msg"]} for e in exc.errors()]
    return _error(422, "invalid_input", "The request could not be processed: " + "; ".join(
        f"{p['field']}: {p['message']}" for p in problems), "See /docs for the expected format.", problems=problems)


@app.exception_handler(StarletteHTTPException)
async def _http(request: Request, exc: StarletteHTTPException):
    if isinstance(exc.detail, dict):
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    return _error(exc.status_code, "http_error", str(exc.detail))


# ---------------------------------------------------------------- logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("unhandled error on %s %s", request.method, request.url.path)
        response = _error(500, "server_error", "Something went wrong on the server. Please try again.")
    ms = (time.perf_counter() - t0) * 1000
    cache_state = getattr(request.state, "cache", "-")
    response.headers["X-Process-Time-ms"] = f"{ms:.2f}"
    response.headers["X-Cache"] = cache_state
    response.headers["X-Content-Type-Options"] = "nosniff"
    query = f"?{request.url.query}" if request.url.query else ""
    logger.info("%s %s%s status=%d latency_ms=%.2f cache=%s", request.method, _safe(request.url.path), _safe(query),
                response.status_code, ms, cache_state)
    return response


# ---------------------------------------------------------------- endpoints
@app.get("/health", summary="Health check and versions in use")
def health():
    return {"status": "ok", "model_file": state.meta["model_file"], "model_version": state.model_version,
            "data_version": state.data_version, "data_matches_model": state.data_matches_model,
            "settings": state.meta["settings"], "candidates": len(state.known_ids), "roles": len(state.roles),
            "uptime_seconds": round(time.time() - state.started, 1), "cache": cache.stats()}


@app.get("/recommend/{candidate_id}", summary="Ranked open roles for a known candidate")
def recommend(request: Request,
              candidate_id: str = PathParam(..., pattern=r"^C\d{4}$", description="e.g. C0001"),
              k: int = Query(5, ge=1, le=50, description="how many roles to return (1 to 50)")):
    if candidate_id not in state.known_ids:
        raise HTTPException(404, detail={"error": "unknown_candidate",
                                         "message": f"No candidate with id {candidate_id}. Ids run from C0001 to C{len(state.known_ids):04d}.",
                                         "hint": "For someone without an id, POST their skills, location and seniority to /recommend/profile."})
    key = (state.model_version, state.data_version, candidate_id, k)
    payload = cache.get(key)
    request.state.cache = "HIT" if payload is not None else "MISS"
    if payload is None:
        payload = {"candidate_id": candidate_id, "k": k, "model_version": state.model_version,
                   "data_version": state.data_version,
                   "recommendations": _items(state.model.explain_rank(candidate_id=candidate_id, k=k))}
        cache.set(key, payload)
    return {**payload, "cached": request.state.cache == "HIT"}


@app.post("/recommend/profile", summary="Ranked open roles for a new profile with no history")
def recommend_profile(request: Request, profile: Profile):
    request.state.cache = "BYPASS"
    warnings = []
    unknown = [s for s in profile.skills if s not in state.skill_vocab]
    if unknown:
        warnings.append(f"Skills not required by any open role were ignored in matching: {', '.join(unknown)}.")
    if profile.location.title() not in state.locations:
        warnings.append(f"Location '{profile.location}' is not one of {', '.join(state.locations)}; no location match was applied.")
    recs = state.model.explain_rank(profile={"skills": profile.skills, "location": profile.location.title(),
                                             "seniority": profile.seniority}, k=profile.k)
    return {"k": profile.k, "model_version": state.model_version, "data_version": state.data_version,
            "warnings": warnings, "recommendations": _items(recs)}


@app.post("/admin/reload", summary="Reload the model from disk and clear the cache")
def reload_model(x_admin_token: str = Header(None)):
    token = os.getenv("ADMIN_TOKEN")
    if not token:
        raise HTTPException(403, detail={"error": "admin_disabled", "message": "Set the ADMIN_TOKEN environment variable to enable reload."})
    if not hmac.compare_digest((x_admin_token or "").encode(), token.encode()):
        raise HTTPException(401, detail={"error": "unauthorized", "message": "Missing or wrong X-Admin-Token header."})
    old = state.model_version
    state.load(); cache.clear()
    logger.info("reload: model %s -> %s, cache cleared", old, state.model_version)
    return {"status": "reloaded", "old_model_version": old, "model_version": state.model_version}


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "api" / "static" / "index.html")
