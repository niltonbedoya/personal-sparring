# personal-sparring

Local-First cognitive sparring partner and decision mentor. A multi-agent LangGraph core
that keeps your profile, active fronts, chronicle and reminders in a local SQLite database,
and talks to you through Telegram via n8n.

> Status: under construction. See [`CLAUDE.md`](./CLAUDE.md) for architecture and rules.

## Quick start (development)

```powershell
uv sync
Copy-Item .env.example .env   # then fill in your own values
uv run pytest
```

## Privacy

Your data stays in `data/` (SQLite) on your machine. Only the minimum context needed for
each turn is sent to the configured LLM provider. Personal profiles live in `docs/private/`,
which is ignored by Git. Use [`docs/perfil_ejemplo.template.md`](docs/perfil_ejemplo.template.md)
as a starting point and import it with `scripts/import_markdown_profile.py`.

## Disclaimer

This is an AI system. It is a thinking aid, not professional advice. Use it under your own
responsibility.
