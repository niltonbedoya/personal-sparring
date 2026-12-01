# Feature: profile import, voice input and voice output (phases 8–10)

Objective: load the user's existing profile into the server database, accept Telegram voice notes (local transcription) and answer voice with audio (local TTS). Branch per phase, PR to `main`, merge after CI is green, deploy with `scripts/deploy.sh`.
Delivery: one PR per phase. Test runner: `uv run pytest`. Lint: `uv run ruff check .`.

## Specs

User quotes are verbatim (Spanish). Decisions taken under the user's standing delegation ("toma las decisiones que consideres mas recomendadas") are marked **Decision**.

- **S1 Profile import** — "meter mi informacion que ya la habia puesto desde el princpio a la base de datos, no al proyecto sino al macmini o donde sea necesario porque ya hay mucho contexto mio y no quiero empeza de 0". The private profile is imported into the server SQLite (never into the repo), streamed over SSH/stdin, after a database backup. The import must not lose information the Case B context relies on.
  - S1a: the profile context caps must fit realistic profiles (life priorities ~1.4k chars, relational dynamics ~1.7k chars) instead of truncating them.
  - S1b: the coping/cognitive style must be populated (the private file gets an explicit "Estilo cognitivo / afrontamiento" bullet drafted from the user's own text).
- **S2 Voice input** — "lo que haga inernamente de trasncribir me parece bien". Telegram voice notes are transcribed locally (Whisper on the server) and processed exactly like a text message. Audio is never persisted; only the transcript, like text today. **Decision**: max 5 minutes per note; the bot token stays only in n8n (n8n downloads the file and forwards it).
- **S3 Voice output** — "cuando responda que me lo diga en voz, es posoble?". When the user speaks, the reply is sent as audio (local TTS, Spanish voice); text messages keep text replies. **Decision**: audio via n8n `sendAudio` (n8n's Telegram node has no `sendVoice`; keeping the token only in n8n), plus the text below the audio so structured blocks can be re-read. Text is cleaned (emojis, bullets, markup) before synthesis.
- **S4 Direct access** — "debe haber una manera para que yo tener un acceso a directo a hablarle". Documented: Telegram mic (hold / slide up to lock), Android "Add to home screen" for the chat, pin chat on iPhone. Real-time calls are not possible with the Bot API.
- **S5 Unsupported messages** — **Decision**: a message that is neither text nor voice gets a short reply saying the bot understands text and voice notes (no silent drop).
- **S6 Methodology** — same as core: TDD with RED observed per rule, RDD per phase, Conventional Commits without AI attribution, CI green before merge, CD after merge, README updated per phase.

## Tasks

| ID | Specs | Route | Status | Evidence |
|----|-------|-------|--------|----------|
| T1 | S1a | inline | done | RED observed on base (1 failing test), GREEN 588 passed |
| T2 | S1b | inline (private file, not versioned) | done | parsed cognitive_style 501 chars, relational 2223 (cap raised to 2500) |
| T3 | S1 | inline (server ops) | done | PR #10 merged+deployed (71d5bd0); DB backup ~/backups/personal-sparring (integrity ok); stdin import: fronts=7 biases=2 chronicle=4, cognitive_style 501 chars, state ACTIVE |
| T4 | S2, S5 | delegated writer (context backstop) | done (PR #11; RDD approved; advisories fixed locally, not pushed) | 7170992 STT port, be12409 unsupported reply, e62c43c voice webhook + n8n, ad0d3f3 Docker model bake; RED observed per rule (stt 26, unsupported 5, voice form 11, voice webhook 35, n8n 3, docker 2); GREEN 663 passed, 6 skipped; ruff clean; tiny model baked+loaded offline via the Dockerfile command; advisories a73d894 (decode cap, chat order, VOICE_MAX_PENDING, 413 tests) + e83d0fe (known limits): RED 6 failing, 413 tests mutation-checked; GREEN 671 passed, 6 skipped |
| T5 | S3, S4 | delegated writer (context backstop) | pending | |

## Log

- **L1 (2026-12-01)** — "analiza bien como lo vas a hacer crea las fases necesarias y me las enseñas, añade tambien a las fases meter mi informacion que ya la habia puesto desde el princpio a la base de datos, no al proyecto sino al macmini o donde sea necesario porque ya hay mucho contexto mio y no quiero empeza de 0"
- **L2 (2026-12-01)** — Voice requests: "lo que no veo es como poder mandar mesajes de voz"; "pero debe haber una manera para que yo tener un acceso a directo a hablarle, lo que haga inernamente de trasncribir me parece bien, pero cuando responda que me lo diga en voz, es posoble?"
- **L3 (2026-12-01)** — Plan approved: "muy bien igual que antes, no pares y toma las decisiones que consideres mas recomendadas."
- **L4** — Research: importer dry-run on the private profile: 7 fronts, 2 biases, 4 chronicle entries; cognitive style empty; life priorities/relational dynamics exceed caps (800/1500). Server: i7-4578U 2C/4T AVX2, 15 GiB RAM. n8n 2.36.8 Telegram node: `sendAudio`, file download, no `sendVoice`; credential cannot be reused by HTTP Request (token in URL path).
- **L5 (2026-12-01)** — T4 evidence from the server benchmark: faster-whisper 1.2.1 decoder breaks on PyAV 19 (`metadata_errors`), so the adapter decodes with PyAV to mono 16 kHz float32; `small` int8 loads ~15 s, ~2.1x realtime; model warmed in a background thread at startup.
- **L6 (2026-12-01)** — RDD advisories fixed: R1-001 decoding stops past VOICE_MAX_SECONDS + 1 s (AudioTooLongError -> "too long" reply); R4-003 a voice turn holds the chat's re-entrant turn lock from transcription to delivery; R4-002/R3 VOICE_MAX_PENDING (default 3) answers "Tengo varias notas de voz en cola; dame un momento y vuelve a enviarla."; R3 413 paths pinned (declared and streamed). Known limits documented: in-flight note lost on restart (R4-001), model fetched by name without revision pin (R1-002), non-message updates not subscribed (R3-unsupported-route).
