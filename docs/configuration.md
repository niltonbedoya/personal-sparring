# Configuration

All settings are read from environment variables or a local `.env` file (never committed).
Secrets have no defaults: the app refuses to start without them.

| Variable | Required | Default | Purpose |
|----------|----------|---------|---------|
| `WEBHOOK_SECRET` | yes | — | Shared secret for the `X-Webhook-Secret` header sent by n8n (>= 16 chars). |
| `ALLOWED_CHAT_IDS` | yes | — | Comma-separated Telegram chat ids allowed to use the bot. |
| `DATABASE_URL` | no | `sqlite:///data/sparring_local.db` | SQLModel URL; PostgreSQL also works. |
| `CHECKPOINT_DB_PATH` | no | `data/checkpoints.db` | LangGraph SQLite checkpointer file. |
| `LLM_PROVIDER` | no | `anthropic` | `anthropic`, `gemini`, `openrouter`, `openai`, `ollama`, or `fake` (offline). |
| `LLM_MODEL` | no | provider default | Explicit LiteLLM model name. |
| `LLM_TEMPERATURE` | no | model default | Sampling temperature (0–1). Unset sends none; a value the model does not support is dropped (e.g. `claude-sonnet-5-5` only accepts 1). |
| `LLM_TIMEOUT_SECONDS` | no | `60` | Per-call timeout. |
| `ANTHROPIC_API_KEY` | per provider | — | Anthropic key. |
| `GEMINI_API_KEY` | per provider | — | Google Gemini key. |
| `OPENROUTER_API_KEY` | per provider | — | OpenRouter key. |
| `OPENAI_API_KEY` | per provider | — | OpenAI key. |
| `OLLAMA_BASE_URL` | no | `http://localhost:11434` | Local Ollama endpoint. |
| `REPLY_STYLE` | no | `conversation` | `conversation`: short, flowing replies that build on the conversation; the Case A/B blocks arrive only as the end-of-topic summary (`/resumen`, asking for the summary, or when the topic is closed). `structured`: the Case A/B blocks on every work or personal turn (previous behaviour). |
| `MEMORY_EVERY_MESSAGES` | no | `8` | Every N new conversational messages, the LLM distills topics, decisions and pending items into the structured memory (`/memoria`), work and personal apart: one extra LLM call per area touched, after the reply has been delivered. `0` disables it. |
| `N8N_OUTBOUND_WEBHOOK_URL` | for delivery | — | n8n webhook that sends messages to Telegram. |
| `N8N_OUTBOUND_SECRET` | for delivery | — | Secret sent as `X-Webhook-Secret` to n8n. |
| `OUTBOUND_TIMEOUT_SECONDS` | no | `30` | Timeout for outbound calls (keep above n8n's Telegram timeout). |
| `STT_PROVIDER` | no | `faster_whisper` | Speech-to-text for voice notes: `faster_whisper` (local Whisper on CPU), `fake` (fixed test transcript, no model) or `none` (voice notes get a "not available" reply). |
| `WHISPER_MODEL` | no | `small` | faster-whisper model name. The Docker image bakes this model at build time (`--build-arg WHISPER_MODEL=...`); a different value at runtime is not available offline. |
| `WHISPER_MODEL_DIR` | no | `data/whisper` (image: `/opt/whisper-models`) | Where the model lives (`<dir>/<model>`). Locally, the model is downloaded here on first use. |
| `WHISPER_CPU_THREADS` | no | `4` | CPU threads for transcription (>= 1). Transcriptions run one at a time. |
| `VOICE_MAX_SECONDS` | no | `300` | Longer voice notes get a short reply instead of being transcribed. Checked against the declared duration and again while decoding (1 s tolerance). |
| `VOICE_MAX_BYTES` | no | `10485760` (10 MB) | Larger audio files get the same reply; the audio beyond the limit is never buffered. |
| `TTS_PROVIDER` | no | `piper` | Spoken replies to voice notes: `piper` (local Piper voice on CPU), `google` (Google Cloud Text-to-Speech: the reply text is sent to Google to be spoken, nothing is stored), `fake` (deterministic test audio, no voice) or `none` (voice notes are answered with text only). Text messages are always answered with text only. |
| `PIPER_VOICE` | no | `es_ES-davefx-medium` | Piper voice name. The Docker image bakes this voice at build time (`--build-arg PIPER_VOICE=...`); a different value at runtime is not available offline. |
| `PIPER_VOICE_DIR` | no | `data/piper` (image: `/opt/piper-voices`) | Folder with `<voice>.onnx` and `<voice>.onnx.json`. Locally: `uv run python -m piper.download_voices --data-dir data/piper es_ES-davefx-medium`. Without the files, voice notes are answered with text only (logged as `unavailable`). |
| `PIPER_SPEAKER_ID` | no | unset | Speaker of a multi-speaker voice, e.g. `es_ES-sharvard-medium`: `0` male, `1` female (see the voice's `speaker_id_map` in `<voice>.onnx.json`). Leave unset for single-speaker voices. |
| `GOOGLE_TTS_API_KEY` | for `google` | — | Google Cloud API key restricted to the Text-to-Speech API (billing must be enabled; the monthly free tier covers personal use). Sent in the `X-Goog-Api-Key` header, never in the URL; never logged. Without it, voice notes are answered with text only (logged as `unavailable`). |
| `GOOGLE_TTS_VOICE` | no | `es-ES-Chirp3-HD-Aoede` | Google voice name; the language code comes from its prefix (`es-ES`, `es-US`…). Chirp 3 HD voices sound the most natural. |
| `TELEGRAM_BOT_TOKEN` | no | unset | Bot token. When set, spoken replies are sent by the API as Telegram **voice notes** (`sendVoice`, OGG/Opus) and the text still goes through n8n. Unset: the reply is an MP3 audio file sent by n8n (`sendAudio`), which Telegram adds to its music playlist. Secret: never logged; failures are reported by type and HTTP status only. |
| `TTS_MAX_CHARS` | no | `1500` | Longest text spoken aloud (>= 200, about 1.5–2 minutes of audio). A longer reply is spoken up to the last full sentence that fits, followed by "El resto está en el mensaje de texto."; the full reply is always sent as text below the audio. |
| `TTS_TIMEOUT_SECONDS` | no | `60` | If synthesis takes longer, the reply is sent as text only (logged as `timeout`). |
| `VOICE_MAX_PENDING` | no | `3` | Voice notes waiting or being transcribed at once (>= 1). One more gets "Tengo varias notas de voz en cola; dame un momento y vuelve a enviarla." right away. |
| `TIMEZONE` | no | `Europe/Madrid` | IANA timezone for reminders and the weekly digest. |
| `WEEKLY_DIGEST_CRON` | no | `0 19 * * sun` | Crontab (minute hour day month weekday) in `TIMEZONE` for the weekly digest. Validated at startup; the weekday must use names (`mon`..`sun`, e.g. `mon-fri`) because APScheduler reads `0` as Monday, not Sunday. A digest missed while the app was down is sent at startup if the cron time is less than 6 hours old. |
| `REMINDER_POLL_SECONDS` | no | `30` | How often due reminders are checked (>= 5). The first check runs at startup (catch-up after downtime). |
| `ENABLE_SCHEDULER` | no | `true` | Runs the reminder poll and the weekly digest in the app process (single uvicorn worker). Disable to run without background jobs. |
| `LOG_LEVEL` | no | `INFO` | Log level for structured JSON logs. |

## Minimal `.env`

```dotenv
WEBHOOK_SECRET=<long random string>
ALLOWED_CHAT_IDS=<your telegram chat id>
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=<your key>
N8N_OUTBOUND_WEBHOOK_URL=<n8n outbound webhook url>
N8N_OUTBOUND_SECRET=<long random string>
```

Generate secrets with:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```
