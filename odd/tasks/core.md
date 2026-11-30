# Feature: personal-sparring core (phases 1–7)

Objective: build the Local-First cognitive sparring core end to end. Branch per phase (`phase-N-*`), PR to `main`, merge after CI is green.
Delivery: one PR per phase, work-unit commits inside. Test runner: `uv run pytest`. Lint: `uv run ruff check .`.

## Specs

Quoted fragments come verbatim from the kickoff request (full text kept locally in `docs/private/`, never versioned).

- **S1 Governance & privacy** — "cero datos personales en el código fuente o repositorio público". Never commit `docs/private/`, `data/`, `.env`, DBs, logs.
- **S2 Methodology** — "TDD siempre, no debemos saltarnos ningún test": RED observed per rule before GREEN, inside every phase. "la rdd sí al final de cada fase".
- **S3 Data boundary** — local: SQLite (profile, fronts, chronicle, reminders, logs), checkpoints, deterministic routing, reminder engine, digest, structural audit. Cloud: LLM reasoning with per-case minimal context; Telegram; n8n.
- **S4 Security** — "Cabecera obligatoria `X-Webhook-Secret` validada por middleware en FastAPI"; "Validación estricta de `ALLOWED_CHAT_IDS`"; "Todas las consultas SQLModel/SQLAlchemy filtran obligatoriamente por `user_id`"; "Encapsulamiento del texto de Telegram en delimitadores (`<user_input>...</user_input>`)"; "Logs estructurados y sanitizados sin API keys ni volcado de datos privados".
- **S5 Onboarding** — "Si el `user_id` es nuevo y no tiene perfil cargado en SQLite, el bot inicia una entrevista natural y breve (3–5 preguntas núcleo) sobre rol/contexto, frentes activos actuales (con peso/estado), prioridades vitales y su **estilo cognitivo / sesgo habitual de afrontamiento**". Plus `scripts/import_markdown_profile.py`.
- **S6 Case A** — 4 blocks: "Destilado en frío (máx. 2 líneas)", "Chequeo de carga y sesgos", "3 Preguntas filtro", "Siguiente paso mínimo".
- **S7 Case B** — 3 blocks: "Separar hechos de interpretación", "Cambio de perspectiva y detección de sesgo de respuesta", "Criterio y límite sano".
- **S8 Chronicle** — categories `decisiones_clave`, `personas_dinamicas`; `/bitacora`; buttons `Guardar` / `Descartar`; "Nunca se persiste una entrada en `chronicle_entries` sin aprobación previa del usuario."
- **S9 Reminders** — "recuérdame X tal día/hora"; "si no se especifica cuándo avisar, pregunta cuándo enviarlo o aplica por defecto **1 hora antes**". User: "no deben fallar".
- **S10 Weekly digest** — "Disparador cron configurable (ej. domingos)" via outbound webhook to n8n.
- **S11 Graph** — exactly 6 nodes `orquestador`, `laboral`, `personal`, `memoria`, `reminder`, `auditor`; auditor `APPROVED` / `REJECTED` "con hasta 2 reintentos". Routing: deterministic rules for commands/states/callbacks, LLM classification for free text.
- **S12 Async webhook** — webhook returns 200 immediately; reply delivered through `N8N_OUTBOUND_WEBHOOK_URL`.
- **S13 LLM** — LiteLLM, Anthropic default, Gemini/OpenRouter/OpenAI/Ollama plug-and-play via `.env`.
- **S14 Delivery** — "Has Commit y push en cada fase, fusiona con Main despues de pasar CI Tests. si necesitas desplegar algo hazlo con un CD despues de pasar los tests". Deploy in Docker on the test server without disturbing other apps.
- **S15 README** — "añade un readme ... llamativo en github, con los logotipos de python, n8n y otras herramientas que usemos, y recuerda actualizarlo cuando sea necesario". Update roadmap/features/structure at the end of every phase.

### Design decisions for phases 3–6 (assumptions made by the agent, open to user change)

**D1 Routing (`orquestador`)** — pure function first, LLM only for free text. Order:
1. `callback_data` starting with `chronicle:` → `memoria`; any other callback → reply "No reconozco esa acción…".
2. `/bitacora` → `memoria`; `/recordatorios` → `reminder`; `/perfil` or `/frentes` → `memoria` (deterministic profile summary); `/ayuda`, `/help` → deterministic help text; `/start` → `personal` (onboarding/welcome); `/saltar` during onboarding → finish onboarding.
3. `User.state == onboarding` → `personal` (onboarding mode).
4. `User.state == esperando_confirmacion_bitacora` and normalized text in {guardar, si, sí, ok, vale} / {descartar, no} → `memoria` approve/discard of the latest pending proposal.
5. User has a reminder with status `awaiting_time` → `reminder`.
6. Otherwise LLM classification `IntentClassification{intent: laboral|personal|memoria|reminder|general, confidence: 0..1, topic_closed: bool}`; `general` → `personal` in general mode; confidence < 0.5 or LLM failure → `personal` general mode.

**D2 Minimal context per case** (`graph/context.py`): laboral = fronts (name, weight, status, next milestone) + professional biases + last 3 `decisiones_clave`; personal Case B = cognitive style + relational dynamics (≤1500 chars) + life priorities (≤800) + last 5 `personas_dinamicas`; reminder = timezone + local now; memoria = front names + last 12 turns. History = last 6 turns (≤500 chars each). All user-authored text (current message and history) is fenced as untrusted.

**D3 Case A / Case B** — specialists return Pydantic models via `complete_structured`, rendered deterministically: Case A `CaseAResponse{destilado, chequeo_carga, frentes_referenciados[], sesgos_detectados[], preguntas_filtro[3], siguiente_paso}` → blocks "🧊 Destilado en frío", "⚖️ Chequeo de carga y sesgos", "❓ 3 preguntas filtro", "👣 Siguiente paso mínimo". Case B `CaseBResponse{hechos, interpretaciones, perspectiva_otro, sesgo_respuesta, necesidad_real, respuesta_serena, limite_sano}` → blocks "🔍 Hechos vs. interpretación", "🔄 Cambio de perspectiva y sesgo de respuesta", "🧭 Criterio y límite sano". General mode = short free reply.

**D4 Onboarding** (personal node, deterministic questions, `User.onboarding_step`): step 0 welcome + Q1 role/context (mention `/saltar`); Q2 active fronts with weight/status (LLM extraction `FrontsExtraction`, raw text kept in notes on failure); Q3 life priorities; Q4 cognitive style / coping bias; then state `activo` and a summary. Onboarding replies skip the auditor.

**D5 Auditor** — deterministic checks first (Case A: destilado ≤ 2 lines and ≤ 300 chars, exactly 3 questions, every referenced front exists for the user, at least one referenced front when the user has fronts; Case B: all fields non-empty; all: no `<user_input>` / prompt leakage), then LLM `AuditVerdict{verdict: APPROVED|REJECTED, reasons[]}` for tone (direct, non-complacent), grounding (no invented facts vs context) and injection obedience. REJECTED → specialist retried with the reasons, max 2 retries; then a safe fallback reply. Auditor LLM failure → deterministic result only (logged as degraded).

**D6 Chronicle** — `/bitacora` drafts `ChronicleDraft` from the last 12 turns → `ChronicleProposal` (pending) → reply with buttons `Guardar` (`chronicle:save:<id>`) / `Descartar` (`chronicle:discard:<id>`) and state `esperando_confirmacion_bitacora`. Approve/discard via button or text. `topic_closed=true` only appends a suggestion to use `/bitacora` (never auto-saves). Free-text memoria intent → `ProfileUpdate` applied to fronts, with a deterministic summary of changes.

**D7 Reminders** — LLM extracts `ReminderExtraction{task, due_local, has_time, notify_local, notify_offset_minutes}` given local now + timezone; deterministic validation: no date → ask and store `awaiting_time`; date without time → ask time; notify default = due − 1 h (if already past but due is future → now + 1 min); past due → refuse. Confirmation echoes the parsed date in Spanish. Dispatcher polls every `REMINDER_POLL_SECONDS`: due pending reminders → notifier (`reminder:<id>` idempotency key) → `sent` only after success; failures → exponential backoff (cap 60 min), `failed` after 20 attempts (reported in digest + logs); catch-up at startup with "(con retraso)" when > 5 min late. Per-user iteration through `TenantRepository`.

**D8 Weekly digest** — APScheduler cron `WEEKLY_DIGEST_CRON` in `TIMEZONE`; deterministic template (fronts by weight, pending proposals, reminders next 7 days, failed reminders); `DigestRun(user_id, period_key)` unique so a week is sent once; marked only after successful delivery.

## Tasks

| ID | Specs | Route | Status | Commit |
|----|-------|-------|--------|--------|
| T1 Phase 1 foundations (config, models, repos, security, logging, importer) | S1 S4 S5 | inline | done — PR #1 merged (review: 1 blocker + 7 advisories fixed) | 3ce8d71..ad7fdf5 |
| T2 Phase 2 walking skeleton (webhooks, LLM port, notifier, minimal graph, Docker, CI/CD) | S12 S13 S14 S15 | inline | done — PR #2 (review: 1 blocker + 8 advisories fixed) | 144e961..HEAD |
| T3 Phase 3 orchestrator + routing + context minimization | S3 S11 | delegated (context backstop) | implemented on `phase-3-orchestrator`; RDD + PR pending | 3ba80e3..HEAD |
| T4 Phase 4 laboral / personal / auditor + onboarding | S5 S6 S7 S11 | delegated (context backstop) | pending | |
| T5 Phase 5 memoria + chronicle confirmation | S8 | delegated (context backstop) | pending | |
| T6 Phase 6 reminders engine + weekly digest | S9 S10 | delegated (context backstop) | pending | |
| T7 Phase 7 deploy to test server + smoke test | S14 | inline | pending | |

## Log

- **L1 (2026-11-30)** Kickoff request: build `personal-sparring` per the master prompt (phases plan, 6-node LangGraph, Local-First, OWASP). Full text in `docs/private/`.
- **L2 (2026-11-30)** User: "1. corrige, la fase, siemrep TDD, no debemos saltarnos ningun test 2. de acuerdo, acomoda esta parte en un sitio comodo para la elaboracion del codigo 3. aqui el local first no tiene mucho sentido creo yo, analiza que puede ir local y que debe ir el la nube 4. de acuerdo, speralo 5. de acuerdo, me parece bien ... los recordatorios, hazlos como mejor creas, pero no deben fallar, la rdd si al final de cada fase".
- **L3 (2026-11-30)** User authorized: install uv; commit + push per phase, merge to main after CI; reviews per recommendation or Gentle AI ("doy mi consentimiento"); Docker deploy on the test server ("es de pruebas ... tienes mi consentimiento"). Private GitHub repo created for push.
- **L4** Environment: Python 3.12.3 available via `py -3.12`; uv installed via winget.
- **L5 (2026-11-30)** User: "añade un readme cuando tengas la oportunidad para que se muestre llamativo en github, con los logotipos de python, n8n y otras herramientas que usemos, y recuerda actualizarlo cuando sea necesario". Added in Phase 2 (S15).
- **L6** Native Gentle AI review refused Phase 1 (`lens_context_budget_exceeded`, uv.lock makes the candidate too large); RDD done with an independent read-only reviewer instead. Findings: root_path bypass of the webhook middleware (blocker), redaction gaps, CI guard gaps, approval race, BOM, non-atomic import, lax config parsing — all fixed with regression tests in ad7fdf5.
- **L7** `.env.example` creation is denied by the user's permission settings; variables documented in `docs/configuration.md` instead.
- **L8** Phase 2 review: blocker = uncaught storage error in a background turn lost the message and could log private text (fixed: turn-level fallback + `hide_parameters=True`). Advisories fixed: deploy dir guard rails, n8n Telegram node instead of token-in-URL, n8n idempotency dedupe + 30 s outbound timeout, graceful shutdown, checkpoint pruning per turn, litellm `redact_messages_in_exceptions`, 64-byte callback limit, test proving webhooks schedule work in background. Docker image verified on the test server (read-only rootfs, /health ok).
- **L9 (2026-11-30)** Phase 3 (T3: S3, S11 per D1, D2). RED observed before every GREEN: `tests/test_routing.py` and `tests/test_intent_classification.py` (collection error, `graph.routing` missing / `IntentClassification` missing) → GREEN 52; `tests/test_context.py` (module missing) → GREEN 13, then `test_short_history_keeps_every_previous_turn` RED (history slice dropped turns when fewer logs than the limit) → fixed; `tests/test_graph.py` 33 failing against the skeleton graph (topology had 2 nodes, no routing, no auditor path, no `graph.node` logs) → GREEN 38; `tests/test_webhooks_api.py` 5 skeleton-contract tests updated (new users now get the onboarding welcome; LLM tests activate the user first) plus 2 end-to-end tests. Assumptions: a "turn" is one logged message; the 1500-char cap applies to cognitive style and relational dynamics each; personal general mode uses the personal (Case B) whitelist; `/saltar` outside onboarding and unknown commands fall through to classification; classification sends only the fenced current message. Full suite: 218 passed, 6 skipped (pre-existing POSIX-only deploy-script tests on Windows).
- **L10 (2026-11-30)** Phase 3 RDD (independent review): 1 blocker + 4 advisories, each with RED observed first. (1) BLOCKER: `/perfil` and `/frentes` dumps were logged and replayed through history into another case's LLM call. RED: `tests/test_history_hygiene.py` showed COG-MARK/REL-MARK in the laboral prompt and FRONT-MARK/STATUS-MARK in the personal prompt. Fix 7701aab: `TurnOutput` carries `node` + `llm_generated`, the service stores `log_node` in `ConversationLog.node`, and history replays only non-command user text and LLM replies from `laboral`/`personal` (`TenantRepository.recent_conversation`). (2) Profile/chronicle JSON moved out of the system message into a fenced `<user_context>` block covered by `UNTRUSTED_INPUT_RULE`; both fence tags neutralized everywhere (RED: 4 tests in `test_context.py`; c87aad0). (3) A provider failure during intent classification (`LLMUnavailableError` or a provider `LLMError`) now propagates to the runner fallback with a single provider call; invalid output and low confidence still go to personal general (RED: 4 tests counting calls; 60fd28e). (4) Caps: 15 fronts (heaviest first), status/next milestone ≤ 200, 10 biases × 200, chronicle summary/learning/criterion ≤ 300; front notes stay outside the whitelist (RED: 5 tests; 359edac). (5) Accented commands such as `/bitácora` fold like yes/no words (RED: 5 tests; 7793509). Suite: 245 passed, 6 skipped (pre-existing POSIX-only deploy tests).
