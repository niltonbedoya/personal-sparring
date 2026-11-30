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

## Tasks

| ID | Specs | Route | Status | Commit |
|----|-------|-------|--------|--------|
| T1 Phase 1 foundations (config, models, repos, security, logging, importer) | S1 S4 S5 | inline | pending | |
| T2 Phase 2 walking skeleton (webhooks, LLM port, notifier, minimal graph, Docker, CI/CD) | S12 S13 S14 | inline | pending | |
| T3 Phase 3 orchestrator + routing + context minimization | S3 S11 | delegated (context backstop) | pending | |
| T4 Phase 4 laboral / personal / auditor + onboarding | S5 S6 S7 S11 | delegated (context backstop) | pending | |
| T5 Phase 5 memoria + chronicle confirmation | S8 | delegated (context backstop) | pending | |
| T6 Phase 6 reminders engine + weekly digest | S9 S10 | delegated (context backstop) | pending | |
| T7 Phase 7 deploy to test server + smoke test | S14 | inline | pending | |

## Log

- **L1 (2026-11-30)** Kickoff request: build `personal-sparring` per the master prompt (phases plan, 6-node LangGraph, Local-First, OWASP). Full text in `docs/private/`.
- **L2 (2026-11-30)** User: "1. corrige, la fase, siemrep TDD, no debemos saltarnos ningun test 2. de acuerdo, acomoda esta parte en un sitio comodo para la elaboracion del codigo 3. aqui el local first no tiene mucho sentido creo yo, analiza que puede ir local y que debe ir el la nube 4. de acuerdo, speralo 5. de acuerdo, me parece bien ... los recordatorios, hazlos como mejor creas, pero no deben fallar, la rdd si al final de cada fase".
- **L3 (2026-11-30)** User authorized: install uv; commit + push per phase, merge to main after CI; reviews per recommendation or Gentle AI ("doy mi consentimiento"); Docker deploy on the test server ("es de pruebas ... tienes mi consentimiento"). Private GitHub repo created for push.
- **L4** Environment: Python 3.12.3 available via `py -3.12`; uv installed via winget.
