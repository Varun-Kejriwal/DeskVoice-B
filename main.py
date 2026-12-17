import os
import psycopg2
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from livekit import api

app = FastAPI(title="DeskVoice Demo & Admin")

DATABASE_URL = os.getenv("DATABASE_URL")
LIVEKIT_URL = os.getenv("LIVEKIT_URL", "")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY", "")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

def init_db():
    if not DATABASE_URL:
        return "DATABASE_URL not set"
    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS clients (
            id SERIAL PRIMARY KEY,
            name TEXT NOT NULL,
            website_url TEXT,
            bot_name TEXT DEFAULT 'Assistant',
            goal TEXT DEFAULT 'Qualify lead and book a meeting',
            max_discount TEXT DEFAULT '5%',
            chatwoot_account_id INT,
            chatwoot_website_token TEXT
        );
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS knowledge_chunks (
            id SERIAL PRIMARY KEY,
            client_id INT REFERENCES clients(id) ON DELETE CASCADE,
            content TEXT NOT NULL,
            embedding vector(768)
        );
    """)
    conn.commit()
    cur.close()
    conn.close()
    return "Connected & pgvector ready"

@app.get("/", response_class=HTMLResponse)
def home():
    try:
        db_status = init_db()
    except Exception as e:
        db_status = f"DB Error: {e}"

    return f"""
    <html>
      <body style="font-family: sans-serif; max-width: 600px; margin: 40px auto; line-height: 1.6;">
        <h2>DeskVoice AI Backend is Live</h2>
        <ul>
          <li><b>Postgres + pgvector:</b> {db_status}</li>
          <li><b>LiveKit Key:</b> {"Set" if LIVEKIT_API_KEY else "Missing"}</li>
          <li><b>Gemini Key:</b> {"Set" if GEMINI_API_KEY else "Missing"}</li>
        </ul>
      </body>
    </html>
    """

@app.get("/api/token")
def get_livekit_token(room: str = "demo-room", name: str = "Guest"):
    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(name)
        .with_grants(api.VideoGrants(room_join=True, room=room))
    )
    return {"token": token.to_jwt(), "url": LIVEKIT_URL}
