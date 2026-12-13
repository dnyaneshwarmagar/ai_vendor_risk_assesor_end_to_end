# Deploy on GCP free-tier (e2-micro)

Single VM runs **api + ui + nginx** via [`docker-compose.yml`](../docker-compose.yml). The API runs assessments in-process (`VRA_INLINE_QUEUE=1`), so there is no RQ worker or Redis. Neon, Qdrant, Groq, and Tavily stay external.

## Current lab instance

| Field | Value |
|-------|--------|
| Project | `psyched-span-417310` |
| Instance | `vra-app` |
| Zone | `us-central1-a` |
| Type | `e2-micro` |
| App path | `/opt/vendor-risk-assessor` |
| UI | `http://<EXTERNAL_IP>/` |

```bash
gcloud compute instances describe vra-app --zone=us-central1-a --format='get(networkInterfaces[0].accessConfigs[0].natIP)'
```

## One-time VM prep

1. Create Google Cloud project + billing (Always Free still often needs a billing account).
2. `gcloud auth login` and `gcloud config set project <PROJECT_ID>`.
3. Enable Compute Engine; create `e2-micro` in `us-central1` / `us-west1` / `us-east1` with tag `http-server` and a firewall rule for TCP 80.
4. SSH in; add **1–2 GB swap**; install Docker Engine + Compose plugin.
5. Place the app at `/opt/vendor-risk-assessor` with a filled `.env` (never commit secrets).
6. `cd /opt/vendor-risk-assessor && sudo docker compose up -d --build`.

## CI/CD

GitHub Actions ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)):

| Job | When |
|-----|------|
| `unit-tests` | Every push/PR — pytest + offline eval + reason judge (stub LLM) |
| `live-smoke` | After unit-tests, only if Groq/Tavily secrets exist |
| `deploy` | Push to **`main` only** — SSH to the VM, sync git, `docker compose up -d --build`, health check |

### GitHub secrets for deploy

| Secret | Meaning |
|--------|---------|
| `DEPLOY_HOST` | VM external IP |
| `DEPLOY_USER` | SSH user (often your Google username prefix on the VM) |
| `DEPLOY_SSH_KEY` | Private key that can SSH to the VM (e.g. contents of `~/.ssh/google_compute_engine`) |

Optional for live-smoke: `GROQ_API_KEY`, `TAVILY_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`.

CD does **not** use `gcloud` or GCP service-account keys — only SSH.

For `git fetch` on the VM to work, the repo on the box must be a git clone with read access to `origin` (deploy key or public repo). Otherwise keep updating `/opt/vendor-risk-assessor` by syncing files and still use compose rebuild via SSH.

## Smoke

```bash
curl -fsS http://127.0.0.1/api/health   # on the VM
# browser: http://<EXTERNAL_IP>/
```

Expect `llm_provider=groq`, `search_provider=tavily`, `queue=inline`, `redis=false`.

## Cost notes

- Docker itself is not billed.
- One `e2-micro` in a free region is Always Free–eligible; delete unused VMs (e.g. larger machine types).
- Egress and extra disks/APIs can still incur charges — check Billing reports.
