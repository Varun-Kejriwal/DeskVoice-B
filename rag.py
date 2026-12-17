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
GAP_THRESHOLD = 0.55


def get_conn():
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL is not set")
    return psycopg2.connect(db_url)


def init_db() -> str:
    conn = get_conn()
    try:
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
        cur.execute("ALTER TABLE clients ADD COLUMN IF NOT EXISTS pronunciation_notes TEXT DEFAULT '';")
        cur.execute("ALTER TABLE clients ADD COLUMN IF NOT EXISTS voice_name TEXT DEFAULT '';")
        cur.execute("ALTER TABLE clients ADD COLUMN IF NOT EXISTS language_code TEXT DEFAULT '';")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS knowledge_sources (
                id SERIAL PRIMARY KEY,
                client_id INT NOT NULL REFERENCES clients(id) ON DELETE CASCADE,
                source_type TEXT NOT NULL,
                title TEXT NOT NULL,
                source_ref TEXT DEFAULT '',
                status TEXT DEFAULT 'ready',
                updated_at TIMESTAMPTZ DEFAULT NOW()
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
        cur.execute("ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS source_id INT REFERENCES knowledge_sources(id) ON DELETE CASCADE;")
        cur.execute("ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS metadata JSONB DEFAULT '{}'::jsonb;")
        cur.execute("""
            ALTER TABLE knowledge_chunks
            ADD COLUMN IF NOT EXISTS tsv tsvector
            GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED;
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_client ON knowledge_chunks (client_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON knowledge_chunks USING gin (tsv);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_hnsw ON knowledge_chunks USING hnsw (embedding vector_cosine_ops);")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS client_faqs (
                id SERIAL PRIMARY KEY,
                client_id INT NOT NULL REFERENCES clients(id) ON DELETE CASCADE,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                tags TEXT DEFAULT '',
                is_active BOOLEAN DEFAULT TRUE,
                embedding vector(768),
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple', question || ' ' || answer)) STORED,
                updated_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_faqs_client ON client_faqs (client_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_faqs_tsv ON client_faqs USING gin (tsv);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_faqs_hnsw ON client_faqs USING hnsw (embedding vector_cosine_ops);")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS unanswered_questions (
                id SERIAL PRIMARY KEY,
                client_id INT NOT NULL REFERENCES clients(id) ON DELETE CASCADE,
                question TEXT NOT NULL,
                top_score REAL DEFAULT 0,
                channel TEXT DEFAULT 'voice',
                status TEXT DEFAULT 'pending',
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS call_logs (
                id SERIAL PRIMARY KEY,
                client_id INT REFERENCES clients(id) ON DELETE SET NULL,
                room_name TEXT DEFAULT '',
                caller_name TEXT DEFAULT 'Guest',
                model_name TEXT DEFAULT '',
                duration_sec INT DEFAULT 0,
                input_text_tokens INT DEFAULT 0,
                input_cached_tokens INT DEFAULT 0,
                input_audio_tokens INT DEFAULT 0,
                output_text_tokens INT DEFAULT 0,
                output_audio_tokens INT DEFAULT 0,
                est_llm_usd REAL DEFAULT 0,
                transcript TEXT DEFAULT '',
                created_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)
        conn.commit()
        cur.close()
        return "Connected, pgvector & Hybrid RAG ready"
    finally:
        conn.close()


def _genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    return genai.Client(api_key=api_key)


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return vec if norm == 0 else [x / norm for x in vec]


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
    length = len(clean)
    while start < length:
        end = min(start + size, length)
        if end < length:
            split = max(
                clean.rfind(". ", start, end),
                clean.rfind("? ", start, end),
                clean.rfind("! ", start, end),
            )
            if split > start + size // 2:
                end = split + 1
            else:
                space = clean.rfind(" ", start, end)
                if space > start + size // 2:
                    end = space
        piece = clean[start:end].strip()
        if len(piece) >= 20:
            chunks.append(piece)
        if end >= length:
            break
        next_start = max(start + 1, end - overlap)
        if next_start < length:
            ws = clean.find(" ", next_start, end)
            if ws != -1:
                next_start = ws + 1
        start = next_start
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
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "button", "svg", "noscript"]):
        tag.decompose()
    return soup.get_text(separator=" ", strip=True)


def add_knowledge_source(
    client_id: int,
    source_type: str,
    title: str,
    source_ref: str,
    raw_text: str,
) -> tuple[int, int]:
    chunks = chunk_text(raw_text)
    if not chunks:
        return 0, 0
    prefix = f"[{title.strip()}] " if title.strip() else ""
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO knowledge_sources (client_id, source_type, title, source_ref, status)
            VALUES (%s, %s, %s, %s, 'ready')
            RETURNING id
            """,
            (client_id, source_type, title.strip() or source_type, source_ref.strip()),
        )
        source_id = cur.fetchone()[0]
        for ch in chunks:
            full_ch = prefix + ch
            vec = embed_text(full_ch, task_type="RETRIEVAL_DOCUMENT")
            cur.execute(
                """
                INSERT INTO knowledge_chunks (client_id, source_id, content, embedding)
                VALUES (%s, %s, %s, %s::vector)
                """,
                (client_id, source_id, full_ch, _vec_literal(vec)),
            )
        conn.commit()
        cur.close()
        return source_id, len(chunks)
    finally:
        conn.close()


def list_sources(client_id: int) -> list[dict]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT s.id, s.source_type, s.title, s.source_ref, s.updated_at,
                   COUNT(k.id) AS chunk_count
            FROM knowledge_sources s
            LEFT JOIN knowledge_chunks k ON k.source_id = s.id
            WHERE s.client_id = %s
            GROUP BY s.id
            ORDER BY s.id DESC
            """,
            (client_id,),
        )
        rows = cur.fetchall()
        cur.close()
        return [
            {
                "id": r[0],
                "source_type": r[1],
                "title": r[2],
                "source_ref": r[3] or "",
                "updated_at": r[4],
                "chunk_count": r[5],
            }
            for r in rows
        ]
    finally:
        conn.close()


def count_unlinked_chunks(client_id: int) -> int:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT COUNT(*) FROM knowledge_chunks WHERE client_id = %s AND source_id IS NULL",
            (client_id,),
        )
        cnt = cur.fetchone()[0]
        cur.close()
        return cnt
    finally:
        conn.close()


def delete_source(source_id: int) -> None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM knowledge_sources WHERE id = %s", (source_id,))
        conn.commit()
        cur.close()
    finally:
        conn.close()


def delete_unlinked_chunks(client_id: int) -> int:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM knowledge_chunks WHERE client_id = %s AND source_id IS NULL",
            (client_id,),
        )
        deleted = cur.rowcount
        conn.commit()
        cur.close()
        return deleted
    finally:
        conn.close()


def add_faq(client_id: int, question: str, answer: str, tags: str = "") -> int:
    q = question.strip()
    a = answer.strip()
    if not q or not a:
        raise ValueError("Both question and answer are required")
    vec = embed_text(f"Q: {q}\nA: {a}", task_type="RETRIEVAL_DOCUMENT")
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO client_faqs (client_id, question, answer, tags, embedding)
            VALUES (%s, %s, %s, %s, %s::vector)
            RETURNING id
            """,
            (client_id, q, a, tags.strip(), _vec_literal(vec)),
        )
        fid = cur.fetchone()[0]
        conn.commit()
        cur.close()
        return fid
    finally:
        conn.close()


def list_faqs(client_id: int) -> list[dict]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, question, answer, tags, is_active
            FROM client_faqs
            WHERE client_id = %s
            ORDER BY id DESC
            """,
            (client_id,),
        )
        rows = cur.fetchall()
        cur.close()
        return [
            {"id": r[0], "question": r[1], "answer": r[2], "tags": r[3] or "", "is_active": r[4]}
            for r in rows
        ]
    finally:
        conn.close()


def delete_faq(faq_id: int) -> None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM client_faqs WHERE id = %s", (faq_id,))
        conn.commit()
        cur.close()
    finally:
        conn.close()


def log_unanswered(client_id: int, question: str, top_score: float, channel: str = "voice") -> None:
    q = question.strip()
    if not client_id or len(q) < 4:
        return
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO unanswered_questions (client_id, question, top_score, channel)
            SELECT %s, %s, %s, %s
            WHERE NOT EXISTS (
                SELECT 1 FROM unanswered_questions
                WHERE client_id = %s AND LOWER(question) = LOWER(%s) AND status = 'pending'
            )
            """,
            (client_id, q, float(top_score), channel, client_id, q),
        )
        conn.commit()
        cur.close()
    finally:
        conn.close()


def list_unanswered(client_id: Optional[int] = None) -> list[dict]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        if client_id:
            cur.execute(
                """
                SELECT u.id, u.client_id, c.name, u.question, u.top_score, u.channel, u.created_at
                FROM unanswered_questions u
                JOIN clients c ON c.id = u.client_id
                WHERE u.status = 'pending' AND u.client_id = %s
                ORDER BY u.id DESC LIMIT 50
                """,
                (client_id,),
            )
        else:
            cur.execute(
                """
                SELECT u.id, u.client_id, c.name, u.question, u.top_score, u.channel, u.created_at
                FROM unanswered_questions u
                JOIN clients c ON c.id = u.client_id
                WHERE u.status = 'pending'
                ORDER BY u.id DESC LIMIT 50
                """
            )
        rows = cur.fetchall()
        cur.close()
        return [
            {
                "id": r[0],
                "client_id": r[1],
                "client_name": r[2],
                "question": r[3],
                "top_score": round(float(r[4] or 0), 3),
                "channel": r[5],
                "created_at": r[6],
            }
            for r in rows
        ]
    finally:
        conn.close()


def approve_unanswered(gap_id: int, answer: str, tags: str = "") -> Optional[int]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("SELECT client_id, question FROM unanswered_questions WHERE id = %s", (gap_id,))
        row = cur.fetchone()
        cur.close()
    finally:
        conn.close()
    if not row:
        return None
    client_id, question = row
    fid = add_faq(client_id, question, answer, tags)
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("UPDATE unanswered_questions SET status = 'approved' WHERE id = %s", (gap_id,))
        conn.commit()
        cur.close()
        return fid
    finally:
        conn.close()


def dismiss_unanswered(gap_id: int) -> None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("UPDATE unanswered_questions SET status = 'dismissed' WHERE id = %s", (gap_id,))
        conn.commit()
        cur.close()
    finally:
        conn.close()


def search_hybrid(
    client_id: int,
    query: str,
    top_k: int = 4,
    faq_k: int = 3,
    log_gap: bool = False,
    channel: str = "voice",
) -> dict:
    clean_q = re.sub(r"\s+", " ", query or "").strip()
    if not clean_q or not client_id:
        return {"faqs": [], "chunks": [], "best_score": 0.0}

    vec_str = _vec_literal(embed_text(clean_q, task_type="RETRIEVAL_QUERY"))
    params = {"query": clean_q, "vec": vec_str, "client_id": client_id, "top_k": top_k, "faq_k": faq_k}

    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            WITH p AS (
                SELECT websearch_to_tsquery('simple', %(query)s) AS q, %(vec)s::vector AS v
            ),
            fts AS (
                SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, p.q) DESC, id) AS rnk
                FROM client_faqs, p
                WHERE client_id = %(client_id)s AND is_active = TRUE AND tsv @@ p.q
                LIMIT 20
            ),
            vec AS (
                SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> p.v ASC, id) AS rnk
                FROM client_faqs, p
                WHERE client_id = %(client_id)s AND is_active = TRUE
                ORDER BY embedding <=> p.v ASC, id
                LIMIT 20
            )
            SELECT f.id, f.question, f.answer,
                   1 - (f.embedding <=> p.v) AS cosine,
                   COALESCE(1.0 / (60 + fts.rnk), 0.0) + COALESCE(1.0 / (60 + vec.rnk), 0.0) AS rrf
            FROM fts
            FULL OUTER JOIN vec ON fts.id = vec.id
            JOIN client_faqs f ON f.id = COALESCE(fts.id, vec.id)
            CROSS JOIN p
            ORDER BY rrf DESC, cosine DESC
            LIMIT %(faq_k)s
            """,
            params,
        )
        faq_rows = cur.fetchall()

        cur.execute(
            """
            WITH p AS (
                SELECT websearch_to_tsquery('simple', %(query)s) AS q, %(vec)s::vector AS v
            ),
            fts AS (
                SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, p.q) DESC, id) AS rnk
                FROM knowledge_chunks, p
                WHERE client_id = %(client_id)s AND tsv @@ p.q
                LIMIT 20
            ),
            vec AS (
                SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> p.v ASC, id) AS rnk
                FROM knowledge_chunks, p
                WHERE client_id = %(client_id)s
                ORDER BY embedding <=> p.v ASC, id
                LIMIT 20
            )
            SELECT k.id, k.content,
                   1 - (k.embedding <=> p.v) AS cosine,
                   COALESCE(1.0 / (60 + fts.rnk), 0.0) + COALESCE(1.0 / (60 + vec.rnk), 0.0) AS rrf
            FROM fts
            FULL OUTER JOIN vec ON fts.id = vec.id
            JOIN knowledge_chunks k ON k.id = COALESCE(fts.id, vec.id)
            CROSS JOIN p
            ORDER BY rrf DESC, cosine DESC
            LIMIT %(top_k)s
            """,
            params,
        )
        chunk_rows = cur.fetchall()
        cur.close()
    finally:
        conn.close()

    faqs = [
        {"id": r[0], "question": r[1], "answer": r[2], "cosine": round(float(r[3]), 4), "rrf": round(float(r[4]), 5)}
        for r in faq_rows
    ]
    chunks = [
        {"id": r[0], "content": r[1], "cosine": round(float(r[2]), 4), "rrf": round(float(r[3]), 5)}
        for r in chunk_rows
    ]
    best_score = max(
        [f["cosine"] for f in faqs] + [c["cosine"] for c in chunks],
        default=0.0,
    )
    if log_gap and best_score < GAP_THRESHOLD:
        log_unanswered(client_id, clean_q, best_score, channel=channel)

    return {"faqs": faqs, "chunks": chunks, "best_score": round(best_score, 4)}


def save_call_log(
    client_id: Optional[int],
    room_name: str,
    caller_name: str,
    model_name: str,
    duration_sec: int,
    input_text_tokens: int,
    input_cached_tokens: int,
    input_audio_tokens: int,
    output_text_tokens: int,
    output_audio_tokens: int,
    est_llm_usd: float,
    transcript: str,
) -> None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO call_logs (
                client_id, room_name, caller_name, model_name, duration_sec,
                input_text_tokens, input_cached_tokens, input_audio_tokens,
                output_text_tokens, output_audio_tokens, est_llm_usd, transcript
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                client_id or None,
                room_name,
                caller_name,
                model_name,
                max(0, int(duration_sec)),
                int(input_text_tokens),
                int(input_cached_tokens),
                int(input_audio_tokens),
                int(output_text_tokens),
                int(output_audio_tokens),
                round(float(est_llm_usd), 6),
                transcript,
            ),
        )
        conn.commit()
        cur.close()
    finally:
        conn.close()


def list_call_logs(limit: int = 25) -> list[dict]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT l.id, COALESCE(c.name, 'Demo'), l.room_name, l.caller_name, l.model_name,
                   l.duration_sec, l.input_text_tokens, l.input_cached_tokens, l.input_audio_tokens,
                   l.output_text_tokens, l.output_audio_tokens, l.est_llm_usd, l.transcript, l.created_at
            FROM call_logs l
            LEFT JOIN clients c ON c.id = l.client_id
            ORDER BY l.id DESC
            LIMIT %s
            """,
            (limit,),
        )
        rows = cur.fetchall()
        cur.close()
        return [
            {
                "id": r[0],
                "client_name": r[1],
                "room_name": r[2],
                "caller_name": r[3],
                "model_name": r[4],
                "duration_sec": r[5],
                "input_text_tokens": r[6],
                "input_cached_tokens": r[7],
                "input_audio_tokens": r[8],
                "output_text_tokens": r[9],
                "output_audio_tokens": r[10],
                "est_llm_usd": float(r[11] or 0),
                "transcript": r[12] or "",
                "created_at": r[13],
            }
            for r in rows
        ]
    finally:
        conn.close()


def create_client(
    name: str,
    website_url: str,
    bot_name: str,
    goal: str,
    max_discount: str,
    pronunciation_notes: str,
    voice_name: str,
    language_code: str,
    chatwoot_account_id: Optional[int],
    chatwoot_website_token: str,
) -> int:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO clients (
                name, website_url, bot_name, goal, max_discount,
                pronunciation_notes, voice_name, language_code,
                chatwoot_account_id, chatwoot_website_token
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                name.strip(),
                website_url.strip(),
                bot_name.strip() or "Assistant",
                goal.strip() or "Qualify the lead and book a meeting",
                max_discount.strip() or "5%",
                pronunciation_notes.strip(),
                voice_name.strip(),
                language_code.strip(),
                chatwoot_account_id,
                chatwoot_website_token.strip(),
            ),
        )
        cid = cur.fetchone()[0]
        conn.commit()
        cur.close()
        return cid
    finally:
        conn.close()


def update_client(
    client_id: int,
    name: str,
    website_url: str,
    bot_name: str,
    goal: str,
    max_discount: str,
    pronunciation_notes: str,
    voice_name: str,
    language_code: str,
    chatwoot_account_id: Optional[int],
    chatwoot_website_token: str,
) -> None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            UPDATE clients
            SET name = %s, website_url = %s, bot_name = %s, goal = %s, max_discount = %s,
                pronunciation_notes = %s, voice_name = %s, language_code = %s,
                chatwoot_account_id = %s, chatwoot_website_token = %s
            WHERE id = %s
            """,
            (
                name.strip(),
                website_url.strip(),
                bot_name.strip() or "Assistant",
                goal.strip() or "Qualify the lead and book a meeting",
                max_discount.strip() or "5%",
                pronunciation_notes.strip(),
                voice_name.strip(),
                language_code.strip(),
                chatwoot_account_id,
                chatwoot_website_token.strip(),
                client_id,
            ),
        )
        conn.commit()
        cur.close()
    finally:
        conn.close()


def delete_client(client_id: int) -> None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM clients WHERE id = %s", (client_id,))
        conn.commit()
        cur.close()
    finally:
        conn.close()


def list_clients() -> list[dict]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT c.id, c.name, c.website_url, c.bot_name, c.goal, c.max_discount,
                   c.pronunciation_notes, c.voice_name, c.language_code,
                   c.chatwoot_account_id, c.chatwoot_website_token,
                   (SELECT COUNT(*) FROM knowledge_chunks k WHERE k.client_id = c.id) AS chunk_count,
                   (SELECT COUNT(*) FROM client_faqs f WHERE f.client_id = c.id) AS faq_count
            FROM clients c
            ORDER BY c.id ASC
            """
        )
        rows = cur.fetchall()
        cur.close()
        return [
            {
                "id": r[0],
                "name": r[1],
                "website_url": r[2] or "",
                "bot_name": r[3] or "Assistant",
                "goal": r[4] or "",
                "max_discount": r[5] or "",
                "pronunciation_notes": r[6] or "",
                "voice_name": r[7] or "",
                "language_code": r[8] or "",
                "chatwoot_account_id": r[9],
                "chatwoot_website_token": r[10] or "",
                "chunk_count": r[11],
                "faq_count": r[12],
            }
            for r in rows
        ]
    finally:
        conn.close()


def get_client(client_id: int) -> Optional[dict]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, name, website_url, bot_name, goal, max_discount,
                   pronunciation_notes, voice_name, language_code,
                   chatwoot_account_id, chatwoot_website_token
            FROM clients
            WHERE id = %s
            """,
            (client_id,),
        )
        r = cur.fetchone()
        cur.close()
        if not r:
            return None
        return {
            "id": r[0],
            "name": r[1],
            "website_url": r[2] or "",
            "bot_name": r[3] or "Assistant",
            "goal": r[4] or "",
            "max_discount": r[5] or "5%",
            "pronunciation_notes": r[6] or "",
            "voice_name": r[7] or "",
            "language_code": r[8] or "",
            "chatwoot_account_id": r[9],
            "chatwoot_website_token": r[10] or "",
        }
    finally:
        conn.close()
