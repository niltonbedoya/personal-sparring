<div align="center">

# 🥊 personal-sparring

**Your Local-First sparring partner for work and life — growing into an advanced personal assistant.**
A multi-agent AI you talk to on Telegram that helps you decide with a cool head, grounded in
your *real* projects, people and history: honest when it has to be, encouraging when you earn it.

[![CI](https://github.com/niltonbedoya/personal-sparring/actions/workflows/ci.yml/badge.svg)](https://github.com/niltonbedoya/personal-sparring/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic_v2-E92063?logo=pydantic&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
<br>
![n8n](https://img.shields.io/badge/n8n-EA4B71?logo=n8n&logoColor=white)
![Telegram](https://img.shields.io/badge/Telegram-26A5E4?logo=telegram&logoColor=white)
![Anthropic](https://img.shields.io/badge/Claude_(default)-191919?logo=anthropic&logoColor=white)
![LiteLLM](https://img.shields.io/badge/LiteLLM-multi--provider-6E56CF)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![uv](https://img.shields.io/badge/uv-DE5FE9?logo=uv&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-TDD-0A9EDC?logo=pytest&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-D7FF64?logo=ruff&logoColor=black)

</div>

---

## 🧠 What is it, in plain words?

**personal-sparring is a personal assistant you talk to on Telegram, by text or voice, to think
things through before you decide.** It is not a generic chatbot: it knows your context and
remembers it.

- **It knows your world.** Your role, your projects (and which ones are already working), your
  priorities and how you usually react under pressure. You give it this once, through a short
  interview or a profile file, and it keeps it up to date as you talk.
- **It talks with you, not at you.** Replies are short and follow the thread of the
  conversation. It asks the question that moves you forward, celebrates real progress and only
  raises a bias when what you say actually shows it. When you close a topic (or send
  `/resumen`) you get the structured summary: the core of the dilemma, your load, filter
  questions and the smallest next step.
- **Work and personal life, apart but connected.** The same assistant helps with a business
  decision and with a difficult conversation at home. Each area has its own memory and is never
  mixed with the other, but related things are linked, because life does not split neatly.
- **It remembers.** Every few messages it writes down the topics, decisions and pending items
  of the conversation. Key decisions can go into a permanent chronicle, only when you approve
  them. You can see everything it remembers (`/memoria`) and delete any of it (`/olvidar`).
- **It also acts on time.** Reminders in plain language ("recuérdame llamar a Ana el martes a
  las 10") and a weekly summary of your projects, upcoming reminders and the chronicle entries
  waiting for your approval.
- **Your data is yours.** Everything is stored in a small database on your own server. The AI
  model only receives the minimum context each answer needs, never your whole profile.

## 🔭 Where it is heading

The goal is to grow, step by step, from a sparring partner into an **advanced personal
assistant** that helps with the everyday work around your decisions, keeping the same rules:
your data stays local and nothing acts on your behalf without your approval.

- **Email**: read and summarize your inbox, highlight what needs you, and draft replies in your
  style, sent only when you say so.
- **Deeper memory**: find what you said about a topic weeks ago, not only in recent messages.
- **More of your day**: other everyday tools (calendar, documents) as the assistant proves
  useful in real use.

## ✨ Features in detail

| | Feature | Status |
|---|---|---|
| 🧭 | **Case A — work, business, time and load decisions.** Cold distillation, load and bias check against your real active fronts, 3 filter questions, smallest reversible next step. | ✅ |
| 🤝 | **Case B — personal conflicts.** Separates facts from interpretation, detects your habitual response bias, proposes a calm and firm boundary. | ✅ |
| 📓 | **Evolving chronicle.** `/bitacora` drafts a key decision or people dynamic from the recent conversation; **nothing is saved without your explicit `Guardar`** (button or text), and a closed topic only gets a suggestion. | ✅ |
| 🧠 | **Living memory.** Tell it that a front started, changed or closed and it updates your active fronts, with a plain summary of exactly what changed. | ✅ |
| ⏰ | **Reminders that never fail silently.** "Recuérdame X el martes a las 10" → asks for a missing date or time, notifies 1 hour before by default, refuses past dates and echoes the date in Spanish. Stored locally, sent once (conditional claims), retried with exponential backoff, caught up after downtime "(con retraso)". `/recordatorios` lists them with a short code, `/cancelar <código>` cancels one (never one that is already being sent). | ✅ |
| 📊 | **Weekly digest** (configurable cron): active fronts by weight, pending chronicle proposals, reminders for the next 7 days and any reminder that could not be delivered. Deterministic template, sent once per week, retried on delivery failure and caught up at startup when the process was down at cron time. | ✅ |
| 💬 | **A real conversation, summary at the end.** Replies are short and build on what you said; no recap of your profile on every turn. The structured Case A/B blocks arrive when you close the topic, ask for the summary or send `/resumen` (`REPLY_STYLE=structured` brings back blocks on every turn). | ✅ |
| 🚀 | **Knows what already works.** Projects in production count as achievements, not load; biases are raised only with evidence and as a question. `/estado` reviews each project and asks about unknown or stale ones, and adding a new project asks first whether another one was finished. | ✅ |
| 🗂️ | **Structured memory, work and personal apart.** Every few messages it distills **topics, decisions and pending items** into their own rows, linked to the project or person; work and personal memory are stored and loaded separately, with links between related items. `/memoria`, `/pendientes`, `/hecho <código>`, `/olvidar <código\|todo>`. | ✅ |
| 🔀 | **Deterministic orchestrator.** Commands (`/perfil`, `/frentes`, `/estado`, `/resumen`, `/memoria`, `/pendientes`, `/hecho`, `/olvidar`, `/bitacora`, `/recordatorios`, `/cancelar`, `/ayuda`, `/saltar`), buttons and conversation states are routed without the LLM; only free text is classified, and each specialist gets a **minimal, whitelisted context**. | ✅ |
| 🧑‍💼 | **Progressive onboarding:** a 4-question interview (role, active fronts, life priorities, cognitive style) or import of your own Markdown profile. | ✅ |
| 🛡️ | **Auditor gate.** Every LLM reply passes deterministic checks (block shape, real fronts, no prompt leakage) and an LLM review of tone, grounding and injection obedience, with up to 2 retries and a safe fallback. | ✅ |
| 🔐 | **Security first:** webhook secret, chat whitelist, tenant isolation, prompt-injection fencing, sanitized logs. | ✅ |
| 🎙️ | **Voice notes, transcribed locally.** Speak instead of typing: Whisper runs on your own server (audio never stored or sent to the cloud), the transcript is handled exactly like text and the reply shows what was understood. Anything that is not text or voice gets a short explanation instead of silence. | ✅ |
| 🔊 | **It talks back.** Send a voice note and the answer arrives **spoken** (local Piper voice, or a natural Google Chirp 3 HD voice with `TTS_PROVIDER=google`) with the full text below it to re-read the blocks. Emojis and Markdown are cleaned before speaking; if the voice fails, you still get the text. Text messages stay text. | ✅ |
| ⚡ | **Async webhooks:** n8n gets `200` instantly; replies are pushed back, with retries and idempotency. | ✅ |

## 🗣️ Talk to it

1. Open the bot chat in Telegram, **hold the 🎤 mic** and speak (slide up to **lock** for hands-free).
2. It transcribes on your server and answers with an **audio reply + the text** below.
3. One-tap access: **Android** → chat ⋮ menu → *Añadir a la pantalla de inicio*; **iPhone** → pin the chat.

> Real-time calls are not possible with the Telegram Bot API: it is a voice-note conversation.
> Details in [`docs/deployment.md`](docs/deployment.md#talking-to-the-bot).

## 🏗️ Architecture

```mermaid
flowchart LR
    TG[📱 Telegram] <--> N8N[n8n<br/>connector only]
    N8N -- "POST /webhook/*<br/>X-Webhook-Secret" --> API[FastAPI<br/>auth + whitelist]
    API --> G

    subgraph G[LangGraph StateGraph]
        O[orquestador] --> L[laboral<br/>Case A]
        O --> P[personal<br/>Case B + onboarding]
        O --> M[memoria<br/>profile + chronicle]
        O --> R[reminder]
        L --> A[auditor]
        P --> A
        A -. "REJECTED (max 2 retries)" .-> L
        A -.-> P
    end

    G <--> DB[(SQLite<br/>local)]
    G <-. minimal context .-> LLM[☁️ LLM<br/>Claude / Gemini / OpenAI /<br/>OpenRouter / Ollama]
    SCH[APScheduler<br/>reminder poll + weekly digest] <--> DB
    SCH -- reminders / digest --> N8N
    API -- replies --> N8N
```

### 🔒 What stays local, what goes to the cloud

| 🏠 Local (source of truth) | ☁️ Cloud (processing only) |
|---|---|
| SQLite: profile, fronts, chronicle, reminders, conversation history | LLM reasoning with **minimal per-case context** (never the full profile) |
| Checkpoints, logs, secrets | Telegram (messages transit its servers) |
| Deterministic routing, reminder engine, weekly digest, structural audit | n8n public endpoint |

Run `LLM_PROVIDER=ollama` for a 100% local setup.

## 🚀 Quick start

```powershell
git clone https://github.com/niltonbedoya/personal-sparring.git
cd personal-sparring
uv sync
uv run pytest
```

1. Create `.env` following [`docs/configuration.md`](docs/configuration.md).
2. Build the base image once (dependencies and models, ~2 GB): `docker build -f Dockerfile.base -t personal-sparring-base:local .`
3. Run it: `docker compose up -d --build` (see [`docs/deployment.md`](docs/deployment.md) for n8n + Telegram).
4. (Optional) Fill in [`docs/perfil_ejemplo.template.md`](docs/perfil_ejemplo.template.md), save it under `docs/private/` and import it:
   ```powershell
   uv run python scripts/import_markdown_profile.py --file docs/private/my_profile.md --chat-id <your_chat_id>
   ```

## 🗂️ Project structure

```
src/personal_sparring/
├── api/            # FastAPI app, webhook schemas & security
├── graph/          # 6-node StateGraph: routing.py (deterministic rules + intent), context.py
│                   # (minimal per-case context), nodes.py, replies.py (deterministic texts
│                   # and Case A/B rendering), schemas.py (LLM contracts), onboarding.py,
│                   # audit.py (auditor checks), prompts.py (fencing), memoria.py,
│                   # reminders.py (reminder extraction + deterministic validation)
├── scheduler/      # dates.py (Spanish dates, DST-safe), reminders.py (dispatcher with
│                   # backoff), digest.py (weekly digest), jobs.py (APScheduler wiring)
├── llm/            # provider-agnostic LLM port + LiteLLM adapter
├── domain/         # SQLModel tables, enums, clock
├── persistence/    # tenant-scoped repositories (always filtered by user_id)
├── observability/  # structured, sanitized JSON logs
├── stt/            # speech-to-text port + local faster-whisper adapter (voice notes)
├── tts/            # text-to-speech port + local Piper adapter, speech text cleaning
├── notifier.py     # authenticated outbound delivery to n8n
├── service.py      # application layer: webhook -> graph -> reply
├── consolidation.py # structured memory distilled after each delivered reply
└── profile_import.py
scripts/            # profile importer CLI, CD deploy script
tests/              # pytest — synthetic personas only, no network
docs/               # configuration, profile template (docs/private/ is git-ignored)
```

## 🗺️ Roadmap

- [x] **Phase 0** — Governance, privacy rules
- [x] **Phase 1** — Settings, SQLite models, tenant isolation, webhook security, sanitized logs, profile importer, CI
- [x] **Phase 2** — Walking skeleton: async webhooks, LLM port, n8n notifier, Docker, n8n workflow, CD
- [x] **Phase 3** — Orchestrator: deterministic routing, LLM intent classification, minimal per-case context, 6-node graph
- [x] **Phase 4** — Case A / Case B specialists, onboarding interview, auditor with retries
- [x] **Phase 5** — Memory: chronicle proposals with explicit confirmation, front changes from conversation
- [x] **Phase 6** — Reminders engine (extraction, dispatcher with backoff and catch-up) & weekly digest
- [x] **Phase 7** — Deployment to the test server (Docker, CD, smoke test); real-usage test pending your bot, keys and webhook exposure
- [x] **Phase 8** — Private profile imported into the server database (no restart from zero)
- [x] **Phase 9** — Voice input: local Whisper transcription, unsupported-message replies
- [x] **Phase 10** — Voice output: spoken replies to voice notes (local Piper TTS, MP3 via n8n `sendAudio`) + direct-access guide
- [x] **Phase 11** — Conversation mode with end-of-topic summary, project-status awareness (`/estado`, new-project check), encouraging sparring tone, Google Cloud TTS voice
- [x] **Phase 12** — Structured working memory: topics, decisions and pending items distilled every few messages, work and personal apart with cross links
- [ ] **Next** — Tune tone, memory and voice from real use
- [ ] **Future** — Email assistant (read, summarize, draft replies sent only with your approval)
- [ ] **Future** — Search across older conversations; more everyday tools

## 🧪 Engineering method

**SDD → TDD → ODD → RDD**: specs first, strict red-green-refactor for every rule, structured
observability per node, and a review at the end of every phase. Rules for coding agents live in
[`CLAUDE.md`](CLAUDE.md).

## ⚠️ Disclaimer

This is an AI system: a thinking aid, not professional, medical, legal or psychological advice.
Use it under your own responsibility.
