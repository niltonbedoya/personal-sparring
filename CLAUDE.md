# CLAUDE.md — personal-sparring

Master rules for any coding agent working in this repository. `AGENTS.md` points here.

## 1. What this project is

`personal-sparring` is an autonomous **Cognitive Sparring Partner and Decision Mentor**.
It is a **100% agnostic, Local-First core**: anyone can clone it, run it locally, and
personalize it with their own profile. The repository contains **zero personal data**.

## 2. Non-negotiable rules (read first)

1. **Never commit private data.** `docs/private/`, `data/`, `logs/`, `*.db`, `*.sqlite*`, and `.env`
   are ignored and must stay that way. Never weaken `.gitignore`.
2. **Never commit secrets.** API keys, webhook secrets, and chat IDs live only in `.env`.
   Variables are documented in `docs/configuration.md` (no real values).
3. **No personal data in source, tests, fixtures, or docs.** Tests use synthetic personas only.
4. **No cloud persistence, no external telemetry.** Only the minimum context needed for the
   active turn is sent to the LLM provider.
5. **Chronicle entries are never persisted without explicit user approval** (see §6.4).
6. **Every DB query filters by `user_id`.** No exceptions (multi-tenant isolation).
7. Commits follow **Conventional Commits**, with no AI attribution or `Co-Authored-By` lines.

## 3. Methodology (Gentle-AI)

Strict cycle per feature: **SDD → TDD → ODD → RDD**.

| Stage | Meaning in this repo |
|-------|----------------------|
| **SDD** — Spec-Driven | Pydantic v2 contracts and specs are written before logic. Specs quote the user's requirements verbatim. |
| **TDD** — Test-Driven | Red → Green → Refactor with `pytest`. LLM calls use a deterministic `FakeLLM`; tests never hit the network. |
| **ODD** — Observability-Driven | Every graph node emits structured, sanitized logs (node, user hash, duration, outcome). No PII, no secrets. |
| **RDD** — Review-Driven | Each work unit is reviewed against its spec and OWASP Top 10 / LLM Top 10 before delivery. |

Architecture decisions are persisted in **Engram** (project `personal-sparring`).

## 4. Architecture boundaries (Local-First)

```
Telegram ⇄ n8n (connector only) ⇄ FastAPI (auth + whitelist) ⇄ LangGraph core ⇄ SQLite (local)
                                          │
                                     APScheduler ──► n8n outbound webhook ──► Telegram
                                          │
                  spoken replies (optional) ──► Telegram Bot API sendVoice
```

- **Python core** owns all business logic, multi-agent orchestration, reminder engine, and persistence.
- **n8n** is a pure webhook gateway. No business logic in n8n.
- **Single exception:** with `TELEGRAM_BOT_TOKEN` set, the API posts spoken replies to
  Telegram's `sendVoice` itself (n8n's Telegram node has no `sendVoice`). The text of the
  same reply, and everything else, still goes through n8n.
- **Persistence** is local SQLite (`data/sparring_local.db`) via SQLModel; migratable to PostgreSQL
  through `DATABASE_URL`. LangGraph checkpointing also uses local SQLite.
- Hexagonal style: domain and graph logic depend on ports (LLM, repositories, clock, notifier),
  never on concrete adapters. Adapters are swappable (LiteLLM providers, SQLite/Postgres, n8n).

## 5. Planned folder structure

```
personal-sparring/
├── CLAUDE.md / AGENTS.md
├── pyproject.toml            # uv-managed, Python 3.12+
├── docs/configuration.md     # environment variables
├── docker-compose.yml / Dockerfile / Dockerfile.base
├── docs/
│   ├── perfil_ejemplo.template.md        # versioned, agnostic profile template
│   ├── n8n_telegram_workflow.example.json
│   └── private/                          # IGNORED — local-only personal data
├── scripts/
│   └── import_markdown_profile.py        # Markdown profile → local SQLite
├── src/personal_sparring/
│   ├── domain/        # SQLModel models, Pydantic v2 schemas, state enums
│   ├── graph/         # LangGraph StateGraph + 6 nodes
│   ├── llm/           # provider-agnostic LLM port + LiteLLM adapter
│   ├── persistence/   # repositories (always user_id-scoped)
│   ├── api/           # FastAPI app, routers, security middleware
│   ├── scheduler/     # APScheduler jobs (reminders, weekly digest)
│   └── observability/ # structured, sanitized logging
├── tests/             # pytest; FakeLLM; synthetic personas only
├── data/              # IGNORED — SQLite files
└── logs/              # IGNORED
```

## 6. Functional contracts

### 6.1 Conversation states
`onboarding` → `activo` ⇄ `esperando_confirmacion_bitacora`.

### 6.2 LangGraph topology — exactly 6 nodes, strict Pydantic contracts

| Node | Responsibility |
|------|----------------|
| `orquestador` | Classifies intent, manages state, routes deterministically to `laboral`, `personal`, `memoria`, or `reminder`. |
| `laboral` | Case A: project, business, time, and load decisions vs. real `active_fronts` and recorded biases. |
| `personal` | Case B: relational/family conflicts using the user's dynamic cognitive style; runs progressive onboarding. |
| `memoria` | Updates `UserProfile` / `ActiveFront`; drafts `ChronicleEntry` proposals pending approval. |
| `reminder` | Extracts one-off reminders; builds the weekly digest. |
| `auditor` | QA gate: `APPROVED` / `REJECTED`, up to **2 retries**. |

### 6.3 Response protocols

With `REPLY_STYLE=conversation` (default) work and personal turns are short conversational
replies; the blocks below are the end-of-topic summary (`/resumen`, an explicit request or a
closed topic). With `REPLY_STYLE=structured` they are produced on every turn.

**Case A — Project / business / time / load (4 mandatory blocks):**
1. *Destilado en frío* — max 2 lines, the real core of the dilemma.
2. *Chequeo de carga y sesgos* — explicit contrast against the user's real `active_fronts` and recorded biases (new fronts, over-engineering).
3. *3 preguntas filtro* — opportunity cost and minimal validation.
4. *Siguiente paso mínimo* — the smallest, reversible action.

**Case B — Personal conflicts / relationships (3 mandatory blocks):**
1. *Separar hechos de interpretación.*
2. *Cambio de perspectiva y detección de sesgo de respuesta* (against the user's recorded coping style).
3. *Criterio y límite sano* — crossing prior `chronicle_entries` when they exist.

### 6.4 Chronicle (bitácora)
- Categories: `decisiones_clave`, `personas_dinamicas` (date, objective summary, learning, applicable criterion).
- Triggered on topic closure or `/bitacora`: draft Markdown proposal → explicit confirmation
  (Telegram inline buttons `Guardar` / `Descartar`).
- **Inviolable:** nothing is written to `chronicle_entries` without prior user approval.

### 6.4b Structured working memory
- Every `MEMORY_EVERY_MESSAGES` conversational messages (after the reply is delivered), the
  LLM distills topics (`tema`), decisions (`decision`) and pending items (`pendiente`) into
  `memory_items`, one row each, linked to a front (work) or a person (personal).
- **Work and personal never mix:** each message belongs to the domain of the node that
  answered it, each domain is distilled in its own call and loaded only into its own
  context; a related item of the other domain is linked by id and shown by title only.
- Unlike the chronicle, it is automatic working memory: always visible (`/memoria`,
  `/pendientes`) and deletable (`/olvidar <código>` / `/olvidar todo`).

### 6.5 Reminders and proactivity
- Natural-language one-off reminders: extract task + datetime. If the notify time is missing,
  ask, or default to **1 hour before**.
- Configurable weekly check (cron, e.g. Sundays): active-front load summary + pending decisions,
  sent via authenticated POST to `N8N_OUTBOUND_WEBHOOK_URL`.

### 6.6 Onboarding
New `user_id` without profile → short natural interview (3–5 core questions): role/context,
active fronts (weight/status), life priorities, cognitive style / habitual coping bias.
Never assume a fixed profession. Alternative: import via `scripts/import_markdown_profile.py`.

## 7. Security rules (OWASP Top 10 + LLM Top 10)

- **Webhook auth:** mandatory `X-Webhook-Secret` header, validated by FastAPI middleware with constant-time comparison.
- **Whitelist:** only `ALLOWED_CHAT_IDS` from `.env` are served; everything else is rejected without detail.
- **Tenant isolation (A01):** all SQLModel/SQLAlchemy queries filter by `user_id`; repositories enforce it, never callers.
- **Prompt injection (LLM01):** user text is wrapped in `<user_input>...</user_input>` and treated as untrusted data; the `auditor` validates outputs.
- **Sensitive info disclosure (LLM02/LLM06):** logs are structured and sanitized; no API keys, no profile dumps, no raw messages.
- **Excessive agency (LLM08):** agents cannot persist chronicle entries or send outbound messages without the contracted confirmation/flow.
- **Injection (A03):** ORM/parameterized queries only; never build SQL from strings.
- **Secrets (A02/A05):** config via `pydantic-settings` from `.env`; fail fast on missing secrets; no defaults for secrets.
- **Dependencies (A06):** pinned via `uv.lock`.

## 8. Tech stack

- Python 3.12+, `uv` + `pyproject.toml`, Docker / docker-compose (local only).
- FastAPI + Pydantic v2 + pydantic-settings.
- LangGraph (`StateGraph`, SQLite checkpointer).
- LLM via LiteLLM: Anthropic (default, `LLM_PROVIDER=anthropic`), Gemini, OpenRouter, OpenAI, Ollama.
- SQLModel + SQLite (`data/sparring_local.db`), `DATABASE_URL` override.
- APScheduler embedded in FastAPI.
- pytest (+ FakeLLM), ruff.

## 9. Testing rules

- **TDD always, no skipped tests.** One RED test per requested rule, observed failing before implementation, inside every phase.
- Tests go through public interfaces and assert every observable effect (output, status code, persisted rows).
- No network, no real LLM, no real profile data. Temp DBs live outside the worktree.

## 10. Data boundary (what stays local, what goes to the cloud)

| Local (source of truth) | Cloud (processing only) |
|---|---|
| SQLite: profile, fronts, chronicle, reminders, conversation logs, structured memory | LLM: intent classification of free text, Case A/B reasoning, onboarding, chronicle drafting, memory distillation, tone audit |
| LangGraph checkpoints, logs, secrets | Telegram (messages transit its servers) |
| Deterministic routing (commands, states, callbacks), reminder engine, weekly digest (template, no LLM), structural audit | n8n public endpoint |

The LLM only receives the minimal context per case (Case A: fronts + professional biases;
Case B: coping style + relevant chronicle entries; last few turns). Never the full profile.

## 11. Roadmap

Each phase ends with an RDD review and a PR merged to `main` after CI is green.

- **Phase 0** — Scaffolding, governance, private data. ✅
- **Phase 1** — Foundations: settings, SQLModel models, tenant-scoped repositories, webhook security, sanitized logging, Markdown profile importer, CI.
- **Phase 2** — Walking skeleton: async webhooks (200 now, reply via n8n), LLM port + FakeLLM + LiteLLM adapter, outbound notifier, minimal graph, Docker, n8n example workflow, CD script.
- **Phase 3** — Orchestrator: deterministic rules + LLM intent classification, conversation states, per-case context minimization, prompt-injection fencing.
- **Phase 4** — Specialists: `laboral` (Case A), `personal` (Case B + onboarding), `auditor` (structural + LLM checks, 2 retries).
- **Phase 5** — Memory: profile/front updates, chronicle proposals, `/bitacora`, `Guardar`/`Descartar` callbacks.
- **Phase 6** — Reminders engine (DB outbox, retries, catch-up, never silent failure) + weekly digest.
- **Phase 7** — Deploy to the test server, import the private profile, real-usage smoke test, global RDD.
