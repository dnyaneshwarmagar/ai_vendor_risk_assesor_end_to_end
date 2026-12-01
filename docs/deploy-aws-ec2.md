# Deploy on AWS free-tier EC2 (single instance)

Run **API + worker + Streamlit UI** on one micro instance behind **nginx**. Neon, Upstash, Qdrant, Groq, and Tavily stay in the cloud — the EC2 box only runs app containers.

## Architecture choice

**One Docker image**, three services (`api`, `worker`, `ui`) plus `nginx`. Do **not** build separate UI/API images on a 1 GB host, and do **not** embed Streamlit inside FastAPI.

```
Browser → nginx :80 → Streamlit UI
                UI → http://api:8000 (Docker network)
                worker ← Redis queue (Upstash)
```

Compose file: [`docker-compose.yml`](../docker-compose.yml). Nginx config: [`deploy/nginx.conf`](../deploy/nginx.conf).

## EC2 sizing (free tier)

| Item | Suggestion |
|------|------------|
| Instance | `t3.micro` or `t2.micro` (1 GB RAM) — confirm current Free Tier eligibility |
| AMI | Ubuntu 22.04 LTS (or Amazon Linux 2023) |
| Disk | 30 GB gp3 |
| Swap | **1–2 GB** swap file (required; three Python containers OOM without it) |
| Data stores | **Not** on EC2 — use Neon / Upstash / Qdrant Cloud |

If memory is still tight: set `VRA_INLINE_QUEUE=1` in `.env` and stop the `worker` service (API runs jobs in-process). Prefer a separate worker when RAM allows.

## AWS setup (once)

1. New account → enable MFA → pick a region near Neon/Upstash if possible.
2. Launch the micro instance. Prefer **SSM Session Manager** over opening SSH widely.
3. **Security group**
   - Inbound **80** (and **443** when you add TLS) from `0.0.0.0/0` or your IP
   - Inbound **22** only from your IP (if using SSH)
   - Outbound: all (Groq, Tavily, Neon, Upstash, Qdrant)
4. Attach an **Elastic IP** so the public address stays stable.
5. Optional: point a DNS A record at the Elastic IP; add Let’s Encrypt later on nginx.

## On the instance

### Install Docker

```bash
# Ubuntu example
sudo apt-get update
sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
# … follow Docker’s current “Install Docker Engine on Ubuntu” + Compose plugin steps
sudo usermod -aG docker $USER   # then re-login
```

### Add swap (1–2 GB)

```bash
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

### App + secrets

```bash
# clone or copy the project onto the instance
cd project-vendor-risk-assessor
cp .env.example .env   # then edit — never commit .env
nano .env
```

Required in `.env` (values from your cloud consoles):

- `LLM_PROVIDER=groq` + `GROQ_API_KEY`
- `SEARCH_PROVIDER=tavily` + `TAVILY_API_KEY`
- `QDRANT_URL` + `QDRANT_API_KEY`
- `DATABASE_URL` (Neon)
- `REDIS_URL` (Upstash `rediss://…`)
- `VRA_INLINE_QUEUE=0` (use RQ worker)

Compose **forces** `LLM_PROVIDER=groq` and `SEARCH_PROVIDER=tavily` in `environment` so a leftover shell `mock`/`offline` cannot poison containers.

### Start

```bash
docker compose up -d --build
docker compose ps
```

Public UI: `http://<elastic-ip>/`  
API via nginx (optional): `http://<elastic-ip>/api/health`

## Smoke checks

```bash
# From the instance
curl -sS http://127.0.0.1/api/health
docker compose exec api curl -sS http://127.0.0.1:8000/health
```

Expect roughly: `llm_provider=groq`, `search_provider=tavily`, `queue=rq`, `cloud_postgres=true`, `redis=true`.

Then open `http://<elastic-ip>/` in a browser:

1. Sign in as `reviewer`
2. Assess a vendor (e.g. Notion / `notion.com`)
3. Wait until status is `awaiting_approval` (or `BLOCKED` / `CONDITIONAL` / `READY_FOR_APPROVAL`)
4. Approve or Reject

## TLS (optional follow-up)

Terminate HTTPS on nginx (Certbot / ACM) and listen on **443**. Keep Streamlit and uvicorn internal-only (`expose`, not host `ports`).

## Troubleshooting

| Symptom | Likely cause |
|---------|----------------|
| OOM / containers killed | Missing swap; or drop worker + `VRA_INLINE_QUEUE=1` |
| Assess stuck `queued` | Worker not running; Redis URL / TLS |
| UI loads, assess fails | `VRA_API_BASE` must be `http://api:8000` inside compose |
| Tavily unauthorized | Bad/missing `TAVILY_API_KEY` in `.env`; rebuild/recreate containers |
| `LLM_PROVIDER=mock` errors | Stale env; compose already overrides — recreate `worker` |

## Local vs EC2

| | Local | EC2 (this compose) |
|--|--------|---------------------|
| UI entry | `streamlit` on `:8501` | nginx `:80` |
| API published | often `:8000` | internal only (+ `/api/` via nginx) |
| Data | same cloud `.env` | same cloud `.env` |
