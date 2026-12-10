# STLsmasher

Upload an STL, say what the part has to do, mark where it is held and loaded, and get rule-based geometry checks (weak spots, wall thickness, holes, printability and manufacturability). Then ask Gemini questions about the part. The server runs in Docker and can be exposed to the internet through an ngrok tunnel.

## Running it

1. Copy `.env.example` to `.env` and fill in the keys. This step is optional: without `.env` the site still runs, just without chat and the public link.

   | Key | Required | Notes |
   |---|---|---|
   | `GEMINI_API_KEY` | no | From https://aistudio.google.com/apikey. Without it the chat answers `503`; everything else works. |
   | `NGROK_AUTHTOKEN` | no, only for public access | From https://dashboard.ngrok.com/get-started/your-authtoken. Without it the server is only reachable from the machine it runs on. |
   | `NGROK_DOMAIN` | no | A reserved ngrok domain, e.g. `my-app.ngrok-free.app`. |
   | `GEMINI_MODEL` | no | Defaults to `gemini-3.5-flash-lite` (Google retired `gemini-2.5-flash` for new keys). |
   | `HOST`, `PORT` | no | Default to `127.0.0.1` and `8000`. |

2. Start it:

   ```
   docker compose up --build
   ```

   Open http://localhost:8000. If ngrok is configured, the public URL is printed in the log.
   The container installs the CPU-only build of PyTorch (no CUDA download).

   This works the same on Windows, macOS (Intel and Apple Silicon) and Linux. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine on Linux) and start it first. The image is always built for x86_64 because gmsh, used by the stress analysis, has no Linux arm64 build. On Apple Silicon and Windows on Arm, Docker Desktop runs it through emulation automatically, so the first build and the stress analysis are slower there. On an arm64 Linux machine without Docker Desktop, enable emulation once with `docker run --privileged --rm tonistiigi/binfmt --install amd64`.

   To run without Docker instead: `pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `pip install -r server/requirements.txt`, then `python app/main.py` from the `server/` folder. gmsh has pip wheels for Windows, macOS and x86_64 Linux, but not for arm64 Linux.

3. Tests: `pip install -r requirements-dev.txt`, then `pytest` from the repo root. The FEA tests take about 1.5 minutes.

## Endpoints

### Pages

| Method | Path | Returns |
|---|---|---|
| `GET` | `/` | `server/src/home.html` |
| `GET` | `/slap` | `server/src/slap.html` |
| `GET` | `/info` | `server/src/info.html` |
| `GET` | `/analyze` | `server/src/intake.html` (intake questions, supports and loads, geometry checks) |
| `GET` | `/static/...` | Files in `server/src/`, e.g. `/static/style.css` |

### STL

**`POST /stl`** uploads an STL and starts a session.

- Body: `multipart/form-data` with the file in a field named `file`, and optionally `units` (`mm`, `in` or `m`; default `mm`).
- Sets an `HttpOnly` cookie, `stl_session`, which identifies the session for every other endpoint. A new upload replaces the caller's previous session.
- `200` response:
  ```json
  { "filename": "bracket.stl", "file_id": "3f2a…", "units": "mm", "size_bytes": 684, "expires_after_idle_s": 600 }
  ```

**`GET /stl`** returns the session's STL as a file download (`model/stl`).

### Chat

**`POST /chat`** sends a prompt to Gemini about the uploaded STL.

- Body: `{ "prompt": "Where is this part likely to break?" }` (1 to 4000 characters).
- `200` response:
  ```json
  { "reply": "...", "expires_after_idle_s": 600 }
  ```
- The first prompt analyses the STL and gives the results to Gemini once. Later prompts send only the text.

**`GET /chat`** returns the conversation so far:

```json
{
  "filename": "bracket.stl",
  "messages": [
    { "role": "user", "text": "..." },
    { "role": "model", "text": "..." }
  ]
}
```

### Intake and geometry (`server/app/api/intake.py`)

All shapes are the Pydantic models in `server/app/contracts.py` (blueprint section 4). Other engines (FEA, materials, ranking) import the same models.

| Method | Path | Does |
|---|---|---|
| `GET` | `/api/intake/options` | Every choice the intake form offers (modes, processes, applications, materials, printers, load presets) |
| `POST` | `/api/analysis` | Save an `AnalysisRequest` for the uploaded file. `cad_file_id` must be the `file_id` from `POST /stl` (else `409`). Returns the workflow (A to E), what is missing and what that withholds, and whether FEA can run. |
| `GET` | `/api/analysis` | The saved answers and the same summary |
| `POST` | `/api/geometry` | Run the geometry checks (`server/app/engines/geometry.py`) in a worker process, 60 s limit. Uses the saved units and process; an optional JSON body can override `units`, `process_id`, `process_params`. Returns a `GeometryReport`. |
| `GET` | `/api/geometry` | The last `GeometryReport` |
| `POST` | `/api/units` | `{ "units": "in" }` changes the file's units after upload |

Coordinates in regions (where a load or support acts) and in finding locations are in the file's own units and axes; `units` converts them. Forces are in N, pressures in Pa.

Geometry checks: mesh health (watertight, winding, separate bodies, sealed cavities), units sanity, wall thickness (inward ray casts), smallest cross section, sharp inside corners, round holes, and process rules for FDM (min wall vs 2 x nozzle, overhangs, bed contact, best orientation, build volume, warping), resin and powder printing (min wall, trapped material), injection molding (draft, wall uniformity, undercuts), CNC (inside corners vs tool radius, reachability, setups), sheet metal (constant thickness) and casting (draft, hot spots). Each finding says how reliable its method is on an STL. Checks not written yet are listed in `checks_skipped`.

### Strength and Model 1 (`server/app/api/strength.py`)

| Method | Path | Does |
|---|---|---|
| `POST` | `/api/strength` | Runs FEA on the uploaded part with the saved answers (needs a support, a load and a material with sourced datasheet values: PLA for now), then Model 1. Body (optional): `{ "people_at_risk": false, "viewer": true }`. Returns the datasheet-only failure load (badge Simulated), Model 1's corrected failure load with a 90% range or the reasons it refuses (badge AI estimate), the FEA summary and a per-vertex heat map. |
| `GET` | `/api/strength` | The last result |
| `GET` | `/api/model1` | Model card: version, training data kind and size, cross-validation errors |

Model 1 is the FDM strength-knockdown ensemble (blueprint section 8). Training, validation and the refusal rules are described in `training/README.md`. A model trained on synthetic data is never shown as a real prediction; set `MODEL1_ALLOW_SYNTHETIC=1` to see its numbers labelled DEMO.

### Errors

| Code | When |
|---|---|
| `400` | The upload isn't a `.stl` file, or isn't a valid STL. |
| `404` | No active session: nothing uploaded yet, or the session expired. |
| `413` | The STL is larger than 50 MB. |
| `409` | Intake answers name a different upload than the session's. |
| `422` | The prompt or intake answers are invalid, or the STL can't be parsed. |
| `429` | Rate limit hit. The `Retry-After` header says how many seconds to wait. |
| `502` | The Gemini request failed. |
| `503` | 100 sessions are already active, or chat is off because `GEMINI_API_KEY` isn't set. |
| `504` | The geometry checks took longer than 60 s. |

## Sessions and limits

- Sessions are kept in RAM and identified by a random 256-bit ID in the `stl_session` cookie.
- A session is erased 10 minutes after the last upload or prompt. Downloading the STL doesn't reset the timer.
- Uploads: one per IP address every 10 seconds.
- Chat: one message per session every 6 seconds.
- The cookie is `Secure`, except on plain `http://localhost`, where Safari would otherwise drop it.
- Run a single server process. Sessions live in that process's memory, so extra workers wouldn't see them.

## Layout

```
server/
├── Dockerfile
├── requirements.txt
├── app/
│   ├── main.py         # server: endpoints, sessions, Gemini, ngrok
│   ├── contracts.py    # shared Pydantic data contract (loads, supports, materials, findings)
│   ├── api/intake.py   # intake and geometry endpoints
│   ├── api/strength.py # FEA + Model 1 endpoints
│   ├── engines/geometry.py  # geometry checks and region selection
│   ├── engines/fea/    # FEA: gmsh meshing + scikit-fem solve -> stress, safety factor, weak spots (see its README)
│   ├── engines/model1/ # Model 1: features, ensemble network, refusal rules, FEA -> prediction pipeline
│   ├── mesh_utils.py   # mesh transforms for the stress model (not written yet)
│   └── model.py        # PyTorch stress model (not written yet)
└── src/                # HTML pages and style.css (home, slap = upload + 3D viewer + chat, intake = set up an analysis, info = about)
models/fdm_knockdown/   # trained Model 1 versions (v0-synthetic is a code test only)
training/               # Model 1 dataset, training, baselines, bracket predictions (see its README)
data/materials/         # datasheet values with sources (sources.csv)
data/fea/               # datasheet-FEA failure loads of the test pieces (F_fea)
data/model1/            # Model 1 datasets and the saved bracket predictions
tests/                  # pytest; fixtures/ has the L-bracket and other test STLs (make_fixtures.py rebuilds them)
docker-compose.yml
requirements-dev.txt
.env.example
```
