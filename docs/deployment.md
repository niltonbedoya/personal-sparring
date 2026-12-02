# Deployment (Docker + n8n + Telegram)

## Topology

```
Telegram ──► n8n (Telegram Trigger) ──► personal-sparring-api:8000/webhook/{telegram,callback}
            │                            │  200 immediately, turn processed in background
            ├─ voice note: n8n downloads it ──► /webhook/voice (multipart, local Whisper)
            └─ photo, sticker, file… ──► /webhook/unsupported (fixed reply, no LLM)
personal-sparring-api ──► n8n /webhook/sparring-outbound ──► Telegram sendMessage
                                       └─ reply to a voice note: sendAudio (MP3) first
```

- The API listens on `127.0.0.1:${API_PORT:-8095}` on the host and on port 8000 inside Docker.
- n8n reaches the API over a shared Docker network by container name
  (`personal-sparring-api`). Put that network in a server-only
  `docker-compose.override.yml`, which the deploy script never overwrites:

  ```yaml
  services:
    api:
      networks: [default, n8n]
  networks:
    n8n:
      external: true
      name: <name of the network your n8n container uses>
  ```

- Data (SQLite + LangGraph checkpoints) lives in the named volume `personal-sparring_sparring-data`.

## Server `.env`

Create `apps/personal-sparring/.env` on the server (see [configuration.md](configuration.md)):

- `WEBHOOK_SECRET`: same value as the n8n credential **personal-sparring inbound secret**
  (Header Auth, name `X-Webhook-Secret`).
- `N8N_OUTBOUND_WEBHOOK_URL`: `http://n8n:5678/webhook/sparring-outbound` (container name of n8n).
- `N8N_OUTBOUND_SECRET`: same value as the n8n credential **personal-sparring outbound secret**.
- `ALLOWED_CHAT_IDS`, `LLM_PROVIDER` and the provider API key.

## n8n workflow

1. Import [`n8n_telegram_workflow.example.json`](n8n_telegram_workflow.example.json).
2. Create the credentials it references (Telegram bot, two Header Auth secrets). The bot
   token stays inside the n8n Telegram credential; it never appears in URLs or the repo.
3. The outbound webhook uses `responseMode: lastNode`, so the API only marks a message
   as delivered after Telegram accepted it.
4. Deliveries are deduplicated by `idempotency_key` (workflow static data, 24 h), so an API
   retry after a slow Telegram call does not send the message twice. Static data only
   persists for the active (production) workflow.
5. Messages carry either no buttons or exactly two (`Guardar` / `Descartar`), which the
   workflow renders as one fixed row.
6. Replies to voice notes also carry `audio_base64` (MP3), `audio_mime` (`audio/mpeg`) and
   `audio_filename`: **Has audio?** → **Audio to file** (Convert to File, base64 → binary) →
   **Send audio** (Telegram `sendAudio`), then the text goes out as usual. Messages without
   audio keep exactly the previous payload (no audio keys).
7. Activate the workflow. Telegram needs n8n to be reachable over public HTTPS.

## Voice notes

- n8n downloads the voice note with its Telegram credential (**Download voice**) and posts the
  audio plus its metadata as `multipart/form-data` to `/webhook/voice`. The bot token stays in
  n8n; the API never talks to Telegram.
- The API transcribes it locally with faster-whisper (model baked into the image, CPU,
  int8, Spanish, one transcription at a time) and runs the transcript through the same turn
  as a text message. The reply starts with `🎙️ Te entendí: «…»` so you can check what was
  understood.
- The audio is never written to disk, the database or the logs; only the transcript is
  stored, like a text message. Logs carry duration, size, transcription time and transcript
  length only.
- Notes longer than `VOICE_MAX_SECONDS` (5 min) or larger than `VOICE_MAX_BYTES` (10 MB) get a
  short reply instead of being transcribed. The real length is checked while decoding, so a
  wrong declared duration cannot slip a longer note through. With more than
  `VOICE_MAX_PENDING` (3) notes waiting, the next one gets a "busy" reply at once.
- Turns of the same chat keep their order: a text sent right after a voice note is
  answered after it. An unintelligible note gets
  "No pude entender el audio, ¿me lo repites o lo escribes?".
- On the reference server (2 cores) the `small` model transcribes at roughly 2x real time
  (a 1-minute note takes ~30 s). The model loads in the background at startup (~15 s).
- The image is ~0.6–0.7 GB larger than before: faster-whisper, CTranslate2, PyAV and
  onnxruntime, plus the `small` model (~470 MB) downloaded once at build time into
  `/opt/whisper-models`. The first build after this change downloads the model; later builds
  reuse the layer. To bake another model: `docker compose build --build-arg WHISPER_MODEL=base`
  and set the same `WHISPER_MODEL` in `.env` (the container runs offline, so a model that was
  not baked answers "voice not available"). The model takes ~0.5 GB of RAM once loaded.
- Any other message type (photo, sticker, document…) gets
  "Por ahora entiendo mensajes de texto y notas de voz." (**Forward unsupported to API**).

## Spoken replies

- When you send a voice note, the reply comes back as **audio followed by the full text**,
  so the structured blocks can be re-read. Text messages keep text-only replies.
- With `TELEGRAM_BOT_TOKEN` set in the server `.env`, the audio is a **voice note**
  (OGG/Opus, `sendVoice`) sent by the API itself, then the text goes through n8n. This is
  the only message that bypasses n8n: its Telegram node has no `sendVoice`, and an MP3
  audio file joins the client's music playlist (Telegram auto-plays older audios when one
  ends). If the voice note fails, the text is still sent and `voice.delivery` logs
  `failed` with the error type only. Without the token, n8n sends an MP3 (`sendAudio`).
  To add it without printing it, paste it at the prompt:

  ```bash
  read -rs TOKEN && printf 'TELEGRAM_BOT_TOKEN=%s\n' "$TOKEN" >> .env && unset TOKEN
  docker compose up -d --no-build
  ```
- The voice is synthesized locally with Piper (`es_ES-davefx-medium`, Spanish), baked into the
  image under `/opt/piper-voices` (~60 MB) and loaded in the background at startup. The text
  never leaves the server for synthesis; nothing is stored. Syntheses run one at a time.
- Before speaking, the reply is cleaned: emojis, Markdown markers (bold, headings, inline
  code), bullet markers, links and code blocks are removed, each line becomes a sentence, and
  the `🎙️ Te entendí: «…»` echo is shown in the text but never spoken.
- Long replies are spoken up to `TTS_MAX_CHARS` (1500) at a sentence boundary, ending with
  "El resto está en el mensaje de texto.".
- If synthesis fails, the voice is missing or it takes longer than `TTS_TIMEOUT_SECONDS`, the
  reply is sent as text only and a `tts.synthesis` log records the outcome (`failed`,
  `unavailable`, `timeout`, `busy`), sizes and timings only. A synthesis that timed out
  cannot be interrupted: until it ends, later voice turns skip audio at once (`busy`)
  instead of queueing behind it. Fixed notices (voice not understood, too
  long, queue busy) are always text only.
- Benchmark on the reference server: synthesis at ~13x real time and MP3 encoding in ~0.3 s,
  so a 1-minute spoken reply is ready in about 5 s.
- n8n's Telegram node has no `sendVoice`, so the reply is an audio file (with a player and a
  "Respuesta" title) rather than a voice bubble. If converting or sending the audio fails in
  n8n, the run continues and the text is still sent. If the text step fails after the audio
  was sent, the API retry may send the audio again.

### Changing the voice without rebuilding

The image bakes one voice, but any Piper voice can be mounted at runtime. This avoids a
large download on the server:

1. On a workstation: `uv run python -m piper.download_voices --data-dir voices es_ES-sharvard-medium`.
2. Copy `voices/es_ES-sharvard-medium.onnx` and `.onnx.json` to the server, e.g. into
   `~/apps/personal-sparring-voices/` (`scp -l 8000` caps the transfer at ~1 MB/s).
3. In the server's `docker-compose.override.yml` (kept across deploys):

   ```yaml
   services:
     api:
       volumes:
         - /home/<user>/apps/personal-sparring-voices:/opt/piper-voices-local:ro
   ```

4. In the server `.env`: `PIPER_VOICE_DIR=/opt/piper-voices-local`,
   `PIPER_VOICE=es_ES-sharvard-medium` and, for this two-speaker voice, `PIPER_SPEAKER_ID=1`
   (female). Then `docker compose up -d --no-build`.

### Known limits

- A voice note in flight is lost if the container restarts mid-transcription: the audio is
  only in memory and the update id is already marked as processed. Send it again.
- The Whisper model is fetched by name at build time without a revision pin, so a rebuild may
  pick up a newer upload of the same model on the Hugging Face Hub.
- The Telegram Trigger only subscribes to `message` and `callback_query`: edited messages,
  channel posts and other update types never reach n8n, so they get no reply at all (the
  "unsupported" reply covers non-text, non-voice *messages* only).

### Talking to the bot

- **Record**: in the bot chat, hold the microphone button next to the text field and speak;
  release to send. For longer notes, **slide up to lock** the recording and talk hands-free,
  then tap send. The answer comes back spoken (audio) with the text below it.
- **Android shortcut**: open the bot chat → ⋮ menu → *Añadir a la pantalla de inicio*
  (*Add to home screen*). The icon opens the chat directly, ready to hold the mic.
- **iPhone**: swipe right on the chat in the chat list → *Fijar* (*Pin*), so it stays at the
  top.
- Real-time voice calls are not possible with the Telegram Bot API: the conversation is a
  sequence of voice notes and spoken replies.

## Exposing only n8n's webhooks to Telegram

Telegram delivers updates to the Telegram Trigger node through a public HTTPS webhook. If
n8n is private (for example only on a Tailscale tailnet), expose **only the webhook paths**,
never the editor:

- **Dedicated Cloudflare Tunnel (recommended when other apps share a tunnel)**: a separate
  tunnel and a `cloudflared` container on n8n's Docker network, so the existing tunnel and its
  apps are never edited or restarted:

  ```bash
  cloudflared tunnel create n8n-hooks
  # If ~/.cloudflared/config.yml pins another tunnel, the CLI uses THAT one: pass an empty
  # config and the new tunnel's UUID explicitly.
  cloudflared tunnel --config /dev/null route dns --overwrite-dns <new-tunnel-uuid> hooks.example.com
  ```

  ```yaml
  # config.yml mounted into cloudflare/cloudflared (network: n8n's Docker network)
  tunnel: <new-tunnel-uuid>
  credentials-file: /etc/cloudflared/credentials.json
  ingress:
    - hostname: hooks.example.com
      path: ^/webhook/
      service: http://n8n:5678
    - service: http_status:404
  ```

  Then set n8n's webhook base URL (`N8N_WEBHOOK_URL` in recent n8n versions, `WEBHOOK_URL`
  in older ones) to `https://hooks.example.com/` and recreate n8n (`--pull never` avoids an
  unplanned image upgrade). Check: `/webhook/<anything>` answers n8n's JSON 404, while `/`,
  `/rest/…` and `/webhook-test/…` answer an empty 404.

- **Tailscale Funnel**: publish only the webhook path, e.g.
  `tailscale funnel --bg --set-path /webhook/ http://127.0.0.1:5678/webhook/`, and set n8n's
  `WEBHOOK_URL` to the Funnel URL.

Either way the API itself stays on loopback + the Docker network; only n8n talks to it.

## Going-live checklist

1. Create the bot with @BotFather and store its token **only** in the n8n Telegram credential.
2. Find your chat id (e.g. send a message to the bot and read it in the n8n execution) and
   set `ALLOWED_CHAT_IDS` in the server `.env`.
3. Set `LLM_PROVIDER` and its API key in the server `.env` (`fake` answers offline).
4. Copy `WEBHOOK_SECRET` and `N8N_OUTBOUND_SECRET` from the server `.env` into the two n8n
   Header Auth credentials (header name `X-Webhook-Secret`).
5. Expose n8n's webhook paths (previous section), import and activate the workflow.
6. Restart the API after editing `.env`: `docker compose up -d` in the deploy directory.
7. Import your profile (next section) or answer the onboarding interview in Telegram.

## Continuous deployment

```bash
DEPLOY_HOST=user@server scripts/deploy.sh            # deploys origin/main
```

The script refuses to deploy a commit whose CI run did not succeed, replaces the code
(keeping `.env` and `docker-compose.override.yml`), rebuilds the image, restarts the
container and waits for `/health`.

The image comes in two parts:

- **Base image** (`Dockerfile.base`): Python, the dependencies, the Whisper model and the
  Piper voice, about 2 GB to download. The script tags it `personal-sparring-base:<hash>`,
  where the hash covers `Dockerfile.base` without comments or blank lines. Code, README and
  comment edits reuse it.
- **App image** (`Dockerfile`): the code on top of the base. Dependency changes since the
  base was built install here as a small delta.

If the server has no base image for the current hash, the script stops **before touching
anything** (exit 4) instead of downloading 2 GB. To build it, rerun with
`DEPLOY_BUILD_BASE=1`, ideally over a wired connection. On the reference server (Wi-Fi with
Broadcom's `wl` driver), that sustained download twice left the host without network until
a power cycle.

Each base revision is a separate tag of about 2 GB, and deploys do not delete old ones: after
changing `Dockerfile.base`, remove the previous tag with `docker image rm
personal-sparring-base:<old hash>`. The base also keeps its Debian and `uv` layers until
`Dockerfile.base` changes, so OS security patches arrive only when the base is rebuilt
(for example by bumping the Python image tag), not on every deploy.

Both images are built with the classic builder (`DOCKER_BUILDKIT=0 docker build`), and the
container is started with `docker compose up -d --no-build`. BuildKit does not reuse the
classic layer cache.

## Importing a private profile into the container

The container filesystem is read-only, so stream the file through stdin (it never touches
the server disk inside the container). `--replace` deletes **all** the user's active fronts
(also those added in chat) before importing; chronicle entries approved in chat are kept.

```bash
docker exec -i personal-sparring-api python scripts/import_markdown_profile.py \
  --file - --chat-id <chat_id> --dry-run < my_profile.md     # preview counts
docker exec -i personal-sparring-api python scripts/import_markdown_profile.py \
  --file - --chat-id <chat_id> < my_profile.md
```
