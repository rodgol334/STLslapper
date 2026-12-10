"""STL server: upload an STL, describe what it must do, run the geometry checks,
and chat with Gemini about it.

Each upload creates a session in RAM, identified by a random cookie. The first
chat prompt analyses the STL (a geometry summary and the stress-model pipeline
run at the same time) and gives the results to Gemini once. After that, only
prompts are sent. A session is deleted 10 minutes after the last upload or prompt.

Run from the server/ folder:   python app/main.py
Keep to ONE worker process: sessions live in this process's memory.
Neither GEMINI_API_KEY nor NGROK_AUTHTOKEN is needed to run locally: without
them, chat answers 503 and the server is only reachable from this machine.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import multiprocessing
import os
import re
import secrets
import struct
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from dotenv import find_dotenv, load_dotenv
from fastapi import Cookie, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pyngrok import ngrok

# Import the sibling modules at startup so that `python app/main.py` and
# `uvicorn app.main:app` both work.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesh_utils  # noqa: E402,F401  (used by run_stress_model once written)
import model as stress_model  # noqa: E402,F401
import trimesh  # noqa: E402
from api.intake import make_router  # noqa: E402
from api.strength import make_router as make_strength_router  # noqa: E402
from contracts import AnalysisRequest, GeometryReport, LengthUnit, length_scale_to_mm  # noqa: E402

try:  # PyTorch is only needed by the stress model, which isn't written yet
    import torch  # noqa: E402
except ImportError:  # pragma: no cover
    torch = None

load_dotenv(find_dotenv())
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("stl-server")

# ---------------------------------------------------------------- settings
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
NGROK_AUTHTOKEN = os.environ.get("NGROK_AUTHTOKEN")
NGROK_DOMAIN = os.environ.get("NGROK_DOMAIN") or None
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))

SESSION_TTL_S = 10 * 60          # idle time before a session is erased
UPLOAD_INTERVAL_S = 10           # one STL upload per client IP every 10 s
CHAT_INTERVAL_S = 6              # one Gemini message per session every 6 s
MAX_STL_BYTES = 50 * 1024 * 1024
MAX_SESSIONS = 100               # caps total RAM use
MAX_PROMPT_CHARS = 4000
SWEEP_EVERY_S = 30
COOKIE_NAME = "stl_session"
GEOMETRY_TIMEOUT_S = 60         # geometry checks are killed after this
GEOMETRY_WORKERS = 2             # at most this many geometry jobs at once
STRENGTH_TIMEOUT_S = 180        # FEA + Model 1 on an uploaded part
if torch is not None:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU if available
else:
    DEVICE = "cpu"
WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")

SYSTEM_PROMPT = """You are STL Slapper, a structural design assistant for people who make physical parts,
mostly by 3D printing. You are given a summary of one uploaded part (sizes in millimetres) and,
when available, the user's answers about what the part does, how it is loaded and held, and the
results of rule-based geometry checks. Answer the user's questions about where the part is weak,
where to add material, which material and process suit it, how to orient and print it, and how to
change the design to make it stronger.

Rules:
- Be specific to this part. Refer to features by location (for example "the inside corner where the
  two legs meet") and give numbers with units: fillet radii, wall thicknesses, wall counts, infill.
- Use only the numbers you were given or that follow from simple, shown arithmetic. Never invent a
  stress, safety factor or failure load. If no simulation or measurement was provided, say that
  strength numbers need the FEA step and give qualitative guidance instead.
- If the loads, supports, material or units are unknown, say what is missing and what it would change.
- For FDM prints: parts are weakest across layers, so recommend orientations where the main bending
  stress runs along the layers; more walls usually help strength more than more infill.
- Sharp inside corners, thin walls, small cross sections and material around holes are the usual weak
  spots. Point them out when the geometry checks found them.
- Keep answers short: a direct answer first, then up to five concrete suggestions. Plain text, no tables.
- If a question is unrelated to the part, its design, or its manufacture, say you can only help with the part.
"""


# ---------------------------------------------------------------- state
@dataclass
class Session:
    stl: bytes
    filename: str
    last_active: float = field(default_factory=time.monotonic)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    chat: object | None = None            # Gemini AsyncChat, created on first prompt
    history: list[dict] = field(default_factory=list)
    file_id: str = field(default_factory=lambda: uuid.uuid4().hex)  # cad_file_id in the contracts
    units: LengthUnit = "mm"              # what the user says the file's units are
    analysis: AnalysisRequest | None = None   # intake answers
    geometry: GeometryReport | None = None    # last geometry check result
    geometry_key: str | None = None           # inputs that produced `geometry`
    strength: dict | None = None              # last FEA + Model 1 result (api/strength.py)

    def touch(self) -> None:
        self.last_active = time.monotonic()

    def expired(self) -> bool:
        return time.monotonic() - self.last_active > SESSION_TTL_S


class RateLimiter: 
    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.last: dict[str, float] = {}

    def hit(self, key: str) -> None:
        now = time.monotonic()
        wait = self.interval - (now - self.last.get(key, -math.inf))
        if wait > 0:
            retry = math.ceil(wait)
            raise HTTPException(
                status_code=429,
                detail=f"Too many requests. Try again in {retry} s.",
                headers={"Retry-After": str(retry)},
            )
        self.last[key] = now

    def prune(self) -> None:
        cutoff = time.monotonic() - self.interval
        for key in [k for k, t in self.last.items() if t < cutoff]:
            del self.last[key]

sessions: dict[str, Session] = {}
upload_limiter = RateLimiter(UPLOAD_INTERVAL_S)
chat_limiter = RateLimiter(CHAT_INTERVAL_S)
gemini: genai.Client | None = None
geometry_pool: ProcessPoolExecutor | None = None

# ---------------------------------------------------------------- helpers
def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"
    # get the real IP since its behind an Ngrok proxy.

def get_session(session_id: str | None) -> Session:
    session = sessions.get(session_id) if session_id else None
    if session is not None and session.expired():
        sessions.pop(session_id, None)
        session = None
    if session is None:
        raise HTTPException(status_code=404, detail="No active session. Upload an STL first.")
    return session
    # returns sessions and ensures that they aren't old. 

async def read_capped(file: UploadFile) -> bytes:
    chunks, total = [], 0
    while chunk := await file.read(1024 * 1024):
        total += len(chunk)
        if total > MAX_STL_BYTES:
            raise HTTPException(status_code=413, detail=f"STL is larger than {MAX_STL_BYTES // 2**20} MB.")
        chunks.append(chunk)
    return b"".join(chunks)
    # ensures that the STL is not too large. 

def safe_filename(name: str | None) -> str:
    base = os.path.basename(name or "model.stl")
    return re.sub(r"[^\w.\- ]", "_", base)[:100] or "model.stl"
    # erradicates the users' ability to make custom headers. 

def looks_like_stl(data: bytes) -> bool:
    """Cheap check run on upload, before any real parsing."""
    if len(data) >= 84:
        (triangle_count,) = struct.unpack_from("<I", data, 80)
        if len(data) == 84 + 50 * triangle_count: # binary 
            return True
    return data.lstrip()[:5].lower() == b"solid" # ASCII
    # checks if the file is a binary or ASCII STL file.

def describe_mesh(data: bytes, units: LengthUnit = "mm") -> dict:
    try:
        mesh = trimesh.load(io.BytesIO(data), file_type="stl", force="mesh")
    except Exception as exc:
        raise ValueError(f"could not parse STL ({exc})") from exc
    if mesh.is_empty:
        raise ValueError("STL contains no triangles")

    def rounded(values):
        return [round(float(v), 4) for v in values]

    s = length_scale_to_mm(units)
    summary = {
        "triangles": int(len(mesh.faces)),
        "extents_mm": rounded(mesh.extents * s),
        "surface_area_mm2": round(float(mesh.area) * s**2, 4),
        "watertight": bool(mesh.is_watertight),
        "file_units": units,
        "units_note": f"STL files carry no units; the user said this file is in {units}. Sizes are converted to mm.",
    }
    if mesh.is_watertight:
        summary["volume_mm3"] = round(abs(float(mesh.volume)) * s**3, 4)
    return summary
    # tries to explain to gemini what the model looks like via various libraries. More info needed. 

def run_stress_model(data: bytes, device) -> dict | None:

    # TRANSFORM THE MESH
    # RUN STRESS MODEL (move the model and input tensors to `device` with .to(device))

    return None

async def start_chat(session: Session):
    summary, prediction = await asyncio.gather(   # multithreads out the mesh and stress model. 
        asyncio.to_thread(describe_mesh, session.stl, session.units),
        asyncio.to_thread(run_stress_model, session.stl, DEVICE),
        return_exceptions=True,
    )
    if isinstance(summary, Exception):
        raise HTTPException(status_code=422, detail=f"Could not read the STL: {summary}")
    if isinstance(prediction, Exception):
        log.exception("Stress model failed", exc_info=prediction)
        prediction = None

    context = f"{SYSTEM_PROMPT}\n\nFile: {session.filename}\nMesh summary:\n{json.dumps(summary, indent=2)}"
    if prediction is not None:
        context += f"\n\nStress model output:\n{json.dumps(prediction, indent=2, default=str)}"
    if session.analysis is not None:
        a = session.analysis.model_dump(mode="json", exclude={"cad_file_id", "contract_version"})
        context += f"\n\nWhat the user told us about the part:\n{json.dumps(a, indent=2)}"
    if session.geometry is not None:
        g = session.geometry
        checks = [{"severity": f.severity, "title": f.title, "detail": f.detail} for f in g.findings]
        context += f"\n\nGeometry check findings:\n{json.dumps(checks, indent=2)}"

    return gemini.aio.chats.create(
        model=GEMINI_MODEL,
        config=types.GenerateContentConfig(system_instruction=context),
    )
    # reads the STL, processes it, and makes a chat session. 


# ---------------------------------------------------------------- lifecycle
async def sweep_expired() -> None:
    while True:
        await asyncio.sleep(SWEEP_EVERY_S)
        for sid in [sid for sid, s in sessions.items() if s.expired()]:
            sessions.pop(sid, None)
            log.info("Session expired and was erased")
        upload_limiter.prune()
        chat_limiter.prune()
    # prunes expired sessions. 


def open_tunnel():
    if not NGROK_AUTHTOKEN:
        log.warning("NGROK_AUTHTOKEN is not set; serving on %s:%d only", HOST, PORT)
        return None
    ngrok.set_auth_token(NGROK_AUTHTOKEN)
    options = {"domain": NGROK_DOMAIN} if NGROK_DOMAIN else {}
    tunnel = ngrok.connect(PORT, "http", **options)
    log.info("ngrok public URL: %s", tunnel.public_url)
    return tunnel
    # opens the ngrok tunnel. 

@asynccontextmanager
async def lifespan(_: FastAPI):
    global gemini, geometry_pool
    if GEMINI_API_KEY:
        gemini = genai.Client(api_key=GEMINI_API_KEY)
    else:
        log.warning("GEMINI_API_KEY is not set; chat is off, everything else works")
    log.info("Stress model device: %s", DEVICE)
    # spawn, not fork: forking a process that already runs threads can deadlock
    geometry_pool = ProcessPoolExecutor(max_workers=GEOMETRY_WORKERS, mp_context=multiprocessing.get_context("spawn"))
    sweeper = asyncio.create_task(sweep_expired())
    tunnel = await asyncio.to_thread(open_tunnel)
    try:
        yield
    finally:
        sweeper.cancel()
        if tunnel is not None:
            await asyncio.to_thread(ngrok.kill)
        geometry_pool.shutdown(wait=False, cancel_futures=True)
        geometry_pool = None
        sessions.clear()
    # ensures there is a gemini key, cleans ngrok if its off. 

app = FastAPI(title="STL Stress Server", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")  # style.css and other page assets

PAGE_PATHS = {"/", "/slap", "/info", "/analyze"}


@app.middleware("http")
async def revalidate_pages(request: Request, call_next):
    # Pages and style.css change with every deploy. Without this header a browser
    # may keep showing an old style.css (or page) from its cache, so the public
    # link can look different from localhost. "no-cache" still lets the browser
    # cache, but it checks with the server (ETag) before each use.
    response = await call_next(request)
    if request.method == "GET" and (request.url.path.startswith("/static/") or request.url.path in PAGE_PATHS):
        response.headers["Cache-Control"] = "no-cache"
    return response

# ---------------------------------------------------------------- pages
STYLE_LINK = '<link rel="stylesheet" href="/static/style.css">'
# The free ngrok tunnel answers some requests with its "You are about to visit"
# warning page instead of passing them on. A stylesheet that gets that HTML
# instead of CSS is ignored, so the public link showed the pages unstyled.
# Two fixes: the CSS goes inside each page (no separate request to intercept),
# and every fetch() sends the header that tells ngrok to skip the warning.
NGROK_FETCH_HEADER = (
    "<script>(() => { const f = window.fetch; window.fetch = (url, opts = {}) => {"
    " const headers = new Headers(opts.headers || {}); headers.set('ngrok-skip-browser-warning', '1');"
    " return f(url, { ...opts, headers }); }; })();</script>"
)


def page(name: str) -> HTMLResponse:
    with open(os.path.join(WEB_DIR, name), encoding="utf-8") as f:
        html = f.read()
    with open(os.path.join(WEB_DIR, "style.css"), encoding="utf-8") as f:
        css = f.read()
    # motion.css and motion.js (loading screen, page transitions, scroll reveals) are inlined
    # for the same reason as style.css.
    with open(os.path.join(WEB_DIR, "motion.css"), encoding="utf-8") as f:
        motion_css = f.read()
    with open(os.path.join(WEB_DIR, "motion.js"), encoding="utf-8") as f:
        motion_js = f.read()
    html = html.replace(
        STYLE_LINK,
        f"<style>\n{css}\n{motion_css}\n</style>\n  {NGROK_FETCH_HEADER}\n  <script>\n{motion_js}\n</script>",
        1,
    )
    return HTMLResponse(html)


@app.get("/")
async def home_page():
    return page("home.html")


@app.get("/slap")
async def slap_page():
    return page("slap.html")


@app.get("/info")
async def info_page():
    return page("info.html")


@app.get("/analyze")
async def analyze_page():
    return page("intake.html")

# ---------------------------------------------------------------- STL endpoints
@app.post("/stl")
async def upload_stl(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    units: LengthUnit = Form("mm"),
    session_id: str | None = Cookie(None, alias=COOKIE_NAME),
):
    upload_limiter.hit(client_ip(request))

    if not (file.filename or "").lower().endswith(".stl"):
        raise HTTPException(status_code=400, detail="Only .stl files are accepted.")
    data = await read_capped(file)
    if not looks_like_stl(data):
        raise HTTPException(status_code=400, detail="File is not a valid STL.")

    # a new upload replaces the client's previous session.
    if session_id:
        sessions.pop(session_id, None)
    if len(sessions) >= MAX_SESSIONS:
        raise HTTPException(status_code=503, detail="Server is busy. Try again later.")

    new_id = secrets.token_urlsafe(32)  # random ass bits; lots of them. 
    filename = safe_filename(file.filename)
    session = Session(stl=data, filename=filename, units=units)
    sessions[new_id] = session
    # Secure everywhere except plain-http localhost, which some browsers (Safari) won't send Secure cookies to.
    local = request.url.hostname in ("localhost", "127.0.0.1") and request.url.scheme == "http"
    response.set_cookie(COOKIE_NAME, new_id, httponly=True, secure=not local, samesite="lax")
    return {
        "filename": filename,
        "file_id": session.file_id,
        "units": units,
        "size_bytes": len(data),
        "expires_after_idle_s": SESSION_TTL_S,
    }
    # runs the helpers to establish a session once the STL is uploaded and loads the STL into ram. 

@app.get("/stl")
async def download_stl(session_id: str | None = Cookie(None, alias=COOKIE_NAME)):
    session = get_session(session_id)
    return Response(
        content=session.stl,
        media_type="model/stl",
        headers={"Content-Disposition": f'attachment; filename="{session.filename}"'},
    )
    # GET stl endpoint. 

# ---------------------------------------------------------------- Gemini endpoints
class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)


@app.post("/chat")
async def send_prompt(body: ChatRequest, session_id: str | None = Cookie(None, alias=COOKIE_NAME)):
    session = get_session(session_id)
    chat_limiter.hit(session_id)
    session.touch()  # so the sweeper can't erase it while Gemini is answering

    # The lock keeps one session's messages in order; other sessions run in parallel.
    if gemini is None:
        raise HTTPException(status_code=503, detail="Chat is off: the server has no GEMINI_API_KEY.")
    async with session.lock:
        if session.chat is None:
            session.chat = await start_chat(session)
        try:
            reply = await session.chat.send_message(body.prompt)
        except Exception:
            log.exception("Gemini request failed")
            raise HTTPException(status_code=502, detail="Gemini request failed.")
        text = reply.text or ""
        session.history.append({"role": "user", "text": body.prompt})
        session.history.append({"role": "model", "text": text})

    session.touch()  # restart the 10-minute timer
    return {"reply": text, "expires_after_idle_s": SESSION_TTL_S}
    # POST gemini chat endpoint. 

@app.get("/chat")
async def get_history(session_id: str | None = Cookie(None, alias=COOKIE_NAME)):
    session = get_session(session_id)
    return {"filename": session.filename, "messages": session.history}
    # GET gemini chat endpoint.

# ---------------------------------------------------------------- intake and geometry API
app.include_router(make_router(
    get_session=get_session,
    cookie_name=COOKIE_NAME,
    pool=lambda: geometry_pool,
    timeout_s=GEOMETRY_TIMEOUT_S,
))
app.include_router(make_strength_router(
    get_session=get_session,
    cookie_name=COOKIE_NAME,
    pool=lambda: geometry_pool,
    timeout_s=STRENGTH_TIMEOUT_S,
))

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)
