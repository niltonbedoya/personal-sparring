# Deployment (Docker + n8n + Telegram)

## Topology

```
Telegram ──► n8n (Telegram Trigger) ──► personal-sparring-api:8000/webhook/{telegram,callback}
                                         │  200 immediately, turn processed in background
personal-sparring-api ──► n8n /webhook/sparring-outbound ──► Telegram sendMessage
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
2. Create the credentials it references (Telegram bot, two Header Auth secrets).
3. Set the n8n variable `SPARRING_BOT_TOKEN` (used to send messages with inline buttons),
   or replace the *Send to Telegram* node with your preferred approach.
4. The outbound webhook uses `responseMode: lastNode`, so the API only marks a message
   as delivered after Telegram accepted it.
5. Activate the workflow. Telegram needs n8n to be reachable over public HTTPS.

## Continuous deployment

```bash
DEPLOY_HOST=user@server scripts/deploy.sh            # deploys origin/main
```

The script refuses to deploy a commit whose CI run did not succeed, replaces the code
(keeping `.env` and `docker-compose.override.yml`), rebuilds the container and waits for
`/health`.

## Importing a private profile into the container

```bash
docker cp my_profile.md personal-sparring-api:/tmp/profile.md
docker exec personal-sparring-api python scripts/import_markdown_profile.py \
  --file /tmp/profile.md --chat-id <chat_id>
docker exec personal-sparring-api rm /tmp/profile.md
```
