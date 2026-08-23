# Karuṇā FastAPI Backend

## Stack

Python 3.11 · FastAPI 0.111 · SQLAlchemy 2.0 (asyncpg) · Alembic · JWT (HS256) · Gemini 1.5 Flash AI

---

## Quick Start

### 1. Create & activate a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env with your actual values:
#   DATABASE_URL  – asyncpg connection string
#   JWT_SECRET    – at least 32 random characters
#   GEMINI_API_KEY – optional; leave blank for mock AI responses
#   ALLOWED_ORIGINS – comma-separated frontend origins
```

### 4. Run database migrations

```bash
alembic upgrade head
```

> The migration uses `CREATE TABLE IF NOT EXISTS` so it is safe to run against an existing schema.

### 5. Start the development server

```bash
uvicorn main:app --reload --port 8081
```

API is now available at **http://localhost:8081**  
Interactive docs at **http://localhost:8081/docs**

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | — | `postgresql+asyncpg://user:pass@host/db` |
| `JWT_SECRET` | — | HS256 signing secret (min 32 chars) |
| `JWT_ISSUER` | `karuna` | JWT `iss` claim |
| `GEMINI_API_KEY` | *(empty)* | Google Gemini API key; leave blank for mock |
| `ALLOWED_ORIGINS` | `http://localhost:5173,...` | Comma-separated CORS origins |
| `SERVER_PORT` | `8081` | Port for uvicorn |

---

## API Overview

All routes are mounted under `/api`.

### Auth
| Method | Path | Auth | Description |
|---|---|---|---|
| POST | `/api/auth/register` | — | Register (role forced to CITIZEN) |
| POST | `/api/auth/login` | — | Login |
| POST | `/api/auth/refresh` | — | Rotate refresh token |
| POST | `/api/auth/logout` | Bearer | Revoke all refresh tokens |

### Cases
| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/cases` | Bearer | All cases |
| GET | `/api/cases/open` | — | Open cases (status ≠ discharged) |
| GET | `/api/cases/my` | Bearer | My cases (reporter or responder) |
| GET | `/api/cases/{id}` | Bearer | Case detail with donations & adoptions |
| POST | `/api/cases` | Bearer | Create case |
| POST | `/api/cases/{id}/assign` | Bearer | Assign responder |
| POST | `/api/cases/{id}/advance` | Bearer | Advance status |
| POST | `/api/cases/{id}/notes` | Bearer | Append note |

### Donations
| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/donations` | Bearer | All donations |
| GET | `/api/donations/case/{caseId}` | — | Donations for case |
| POST | `/api/donations/case/{caseId}` | — | Create donation |

### Adoptions
| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/adoptions/case/{caseId}` | Bearer | Applications for case |
| POST | `/api/adoptions/case/{caseId}/apply` | — | Submit application |
| PUT | `/api/adoptions/{id}` | Bearer | Update application status |

### AI
| Method | Path | Auth | Description |
|---|---|---|---|
| POST | `/api/ai/triage` | Bearer | Triage animal emergency |
| POST | `/api/ai/pain-index` | Bearer | Glasgow Composite Pain Scale |

### Users
| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/users/responders` | Bearer | List volunteers / vets |

### WebSocket
Connect to `ws://localhost:8081/ws` to receive real-time `{"type":"case_update"}` events on every case write.

---

## Project Structure

```
backend/fastapi/
├── main.py                  # App entrypoint, CORS, WebSocket, router mounts
├── config.py                # Pydantic Settings
├── database.py              # Async engine, session factory, get_db dependency
├── models.py                # SQLAlchemy ORM models (5 tables)
├── schemas.py               # Pydantic request/response models
├── requirements.txt
├── .env.example
├── alembic.ini
├── alembic/
│   ├── env.py               # Async-capable Alembic env
│   ├── script.py.mako       # Migration template
│   └── versions/
│       └── 001_initial_schema.py
├── routers/
│   ├── auth.py
│   ├── cases.py
│   ├── donations.py
│   ├── adoptions.py
│   ├── ai.py
│   └── users.py
└── services/
    ├── jwt_service.py       # Token creation, verification, rotation
    ├── ai_service.py        # Gemini triage + pain index
    └── ws_broadcaster.py    # WebSocket ConnectionManager
```

---

## Notes

- **Access token**: 15-minute lifetime (HS256 JWT).
- **Refresh token**: 7-day lifetime, stored as SHA-256 hash; rotated on each `/refresh` call.
- **AI fallback**: If `GEMINI_API_KEY` is absent or the Gemini call fails, deterministic mock responses are returned based on description keyword matching.
- **WebSocket**: The server only pushes; the client may send any text to keep the connection alive.
