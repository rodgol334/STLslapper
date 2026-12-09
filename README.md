# STLslapper

Upload an STL, then ask Gemini questions about the part. The server runs in Docker and is exposed to the internet through an ngrok tunnel.

## Running it

1. Copy `.env.example` to `.env` and fill in the keys:

   | Key | Required | Notes |
   |---|---|---|
   | `GEMINI_API_KEY` | yes | From https://aistudio.google.com/apikey. The server won't start without it. |
   | `NGROK_AUTHTOKEN` | yes, for public access | From https://dashboard.ngrok.com/get-started/your-authtoken. Without it the server is only reachable from the machine it runs on. |
   | `NGROK_DOMAIN` | no | A reserved ngrok domain, e.g. `my-app.ngrok-free.app`. |
   | `GEMINI_MODEL` | no | Defaults to `gemini-2.5-flash`. |
   | `HOST`, `PORT` | no | Default to `127.0.0.1` and `8000`. |

2. Start it:

   ```
   docker compose up --build
   ```

   The public ngrok URL is printed in the log.

   To run without Docker instead: `pip install -r server/requirements.txt`, then `python app/main.py` from the `server/` folder.

## Endpoints

### Pages

| Method | Path | Returns |
|---|---|---|
| `GET` | `/` | `server/src/home.html` |
| `GET` | `/slap` | `server/src/slap.html` |
| `GET` | `/info` | `server/src/info.html` |
| `GET` | `/static/...` | Files in `server/src/`, e.g. `/static/style.css` |

### STL

**`POST /stl`** uploads an STL and starts a session.

- Body: `multipart/form-data` with the file in a field named `file`.
- Sets an `HttpOnly` cookie, `stl_session`, which identifies the session for every other endpoint. A new upload replaces the caller's previous session.
- `200` response:
  ```json
  { "filename": "bracket.stl", "size_bytes": 684, "expires_after_idle_s": 600 }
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

### Errors

| Code | When |
|---|---|
| `400` | The upload isn't a `.stl` file, or isn't a valid STL. |
| `404` | No active session: nothing uploaded yet, or the session expired. |
| `413` | The STL is larger than 50 MB. |
| `422` | The prompt is missing, empty or too long, or the STL can't be parsed on the first prompt. |
| `429` | Rate limit hit. The `Retry-After` header says how many seconds to wait. |
| `502` | The Gemini request failed. |
| `503` | 100 sessions are already active. |

## Sessions and limits

- Sessions are kept in RAM and identified by a random 256-bit ID in the `stl_session` cookie.
- A session is erased 10 minutes after the last upload or prompt. Downloading the STL doesn't reset the timer.
- Uploads: one per IP address every 10 seconds.
- Chat: one message per session every 6 seconds.
- The cookie is `Secure`, so the browser only sends it over HTTPS or to `localhost`.
- Run a single server process. Sessions live in that process's memory, so extra workers wouldn't see them.

## Layout

```
server/
├── Dockerfile
├── requirements.txt
├── app/
│   ├── main.py         # server: endpoints, sessions, Gemini, ngrok
│   ├── mesh_utils.py   # mesh transforms for the stress model (not written yet)
│   └── model.py        # PyTorch stress model (not written yet)
└── src/                # HTML pages and style.css (home, slap = upload + 3D viewer + chat, info = about)
docker-compose.yml
.env.example
```
