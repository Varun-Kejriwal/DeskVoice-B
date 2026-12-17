import io
import math
import os
import re
from typing import Optional

import httpx
import psycopg2
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from pypdf import PdfReader

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIMS = 768


def get_conn():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL is not set")
    return psycopg2.connect(db_url)


def init_db() -> str:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS clients (
            id SERIAL PRIMARY KEY,
            name TEXT NOT NULL,
            website_url TEXT DEFAULT '',
            bot_name TEXT DEFAULT 'Assistant',
            goal TEXT DEFAULT 'Qualify the lead and book a meeting',
            max_discount TEXT DEFAULT '5%',
            chatwoot_account_id INT,
            chatwoot_website_token TEXT DEFAULT ''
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


def _genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    return genai.Client(api_key=api_key)


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return vec
    return [x / norm for x in vec]


def embed_text(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
    client = _genai_client()
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBED_DIMS,
            task_type=task_type,
        ),
    )
    return _normalize(list(result.embeddings[0].values))


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    clean = re.sub(r"\s+", " ", text or "").strip()
    if not clean:
        return []
    chunks = []
    start = 0
    while start < len(clean):
        end = start + size
        piece = clean[start:end].strip()
        if len(piece) >= 20:
            chunks.append(piece)
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return chunks


def extract_pdf_text(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def scrape_url_text(url: str) -> str:
    url = url.strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError("URL must start with http:// or https://")
    resp = httpx.get(
        url,
        timeout=15.0,
        follow_redirects=True,
        headers={"User-Agent": "DeskVoiceBot/1.0"},
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "noscript"]):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True)


def add_knowledge(client_id: int, raw_text: str) -> int:
    chunks = chunk_text(raw_text)
    if not chunks:
        return 0
    conn = get_conn()
    cur = conn.cursor()
    for ch in chunks:
        vec = embed_text(ch, task_type="RETRIEVAL_DOCUMENT")
        cur.execute(
            "INSERT INTO knowledge_chunks (client_id, content, embedding) VALUES (%s, %s, %s::vector)",
            (client_id, ch, _vec_literal(vec)),
        )
    conn.commit()
    cur.close()
    conn.close()
    return len(chunks)


def search_knowledge(client_id: int, query: str, top_k: int = 4) -> list[dict]:
    vec = embed_text(query, task_type="RETRIEVAL_QUERY")
    vec_str = _vec_literal(vec)
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT content, 1 - (embedding <=> %s::vector) AS score
        FROM knowledge_chunks
        WHERE client_id = %s
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """,
        (vec_str, client_id, vec_str, top_k),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return [{"content": r[0], "score": round(float(r[1]), 4)} for r in rows]


def create_client(
    name: str,
    website_url: str,
    bot_name: str,
    goal: str,
    max_discount: str,
    chatwoot_account_id: Optional[int],
    chatwoot_website_token: str,
) -> int:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO clients
            (name, website_url, bot_name, goal, max_discount, chatwoot_account_id, chatwoot_website_token)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        (
            name.strip(),
            website_url.strip(),
            bot_name.strip() or "Assistant",
            goal.strip() or "Qualify the lead and book a meeting",
            max_discount.strip() or "5%",
            chatwoot_account_id,
            chatwoot_website_token.strip(),
        ),
    )
    cid = cur.fetchone()[0]
    conn.commit()
    cur.close()
    conn.close()
    return cid


def delete_client(client_id: int) -> None:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("DELETE FROM clients WHERE id = %s", (client_id,))
    conn.commit()
    cur.close()
    conn.close()


def list_clients() -> list[dict]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT c.id, c.name, c.website_url, c.bot_name, c.goal, c.max_discount,
               c.chatwoot_account_id, c.chatwoot_website_token,
               COUNT(k.id) AS chunk_count
        FROM clients c
        LEFT JOIN knowledge_chunks k ON k.client_id = c.id
        GROUP BY c.id
        ORDER BY c.id ASC
        """
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return [
        {
            "id": r[0],
            "name": r[1],
            "website_url": r[2] or "",
            "bot_name": r[3] or "Assistant",
            "goal": r[4] or "",
            "max_discount": r[5] or "",
            "chatwoot_account_id": r[6],
            "chatwoot_website_token": r[7] or "",
            "chunk_count": r[8],
        }
        for r in rows
    ]


def get_client(client_id: int) -> Optional[dict]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, name, website_url, bot_name, goal, max_discount
        FROM clients
        WHERE id = %s
        """,
        (client_id,),
    )
    r = cur.fetchone()
    cur.close()
    conn.close()
    if not r:
        return None
    return {
        "id": r[0],
        "name": r[1],
        "website_url": r[2] or "",
        "bot_name": r[3] or "Assistant",
        "goal": r[4] or "",
        "max_discount": r[5] or "5%",
    }
