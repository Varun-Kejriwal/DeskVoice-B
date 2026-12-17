import html
import os
import secrets
import uuid
from typing import Optional
from urllib.parse import quote_plus

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from livekit import api

import rag

app = FastAPI(title="DeskVoice Demo & Admin")
security = HTTPBasic()

LIVEKIT_URL = os.getenv("LIVEKIT_URL", "")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY", "")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")


def require_admin(credentials: HTTPBasicCredentials = Depends(security)):
    if not ADMIN_PASSWORD:
        raise HTTPException(
            status_code=503,
            detail="Set ADMIN_PASSWORD in Coolify Environment Variables to unlock /admin.",
        )
    ok = secrets.compare_digest(credentials.password, ADMIN_PASSWORD)
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid admin password",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


@app.on_event("startup")
def startup():
    try:
        rag.init_db()
    except Exception:
        pass


@app.get("/", response_class=HTMLResponse)
def home():
    try:
        db_status = rag.init_db()
    except Exception as e:
        db_status = f"DB Error: {html.escape(str(e))}"

    return f"""
    <html>
      <body style="font-family: system-ui, sans-serif; max-width: 640px; margin: 48px auto; line-height: 1.6; padding: 0 16px;">
        <h2>DeskVoice AI Backend is Live</h2>
        <ul>
          <li><b>Postgres + pgvector:</b> {db_status}</li>
          <li><b>LiveKit Key:</b> {"Set" if LIVEKIT_API_KEY else "Missing"}</li>
          <li><b>Gemini Key:</b> {"Set" if GEMINI_API_KEY else "Missing"}</li>
          <li><b>Admin Password:</b> {"Set" if ADMIN_PASSWORD else "Missing (set ADMIN_PASSWORD in Coolify)"}</li>
        </ul>
        <p style="margin-top: 24px;">
          <a href="/admin" style="padding: 10px 16px; background: #111; color: #fff; text-decoration: none; border-radius: 6px; margin-right: 10px;">Open Admin & RAG</a>
          <a href="/demo" style="padding: 10px 16px; background: #2563eb; color: #fff; text-decoration: none; border-radius: 6px;">Open Voice Demo</a>
        </p>
      </body>
    </html>
    """


@app.get("/admin", response_class=HTMLResponse)
def admin_page(msg: str = "", q: str = "", test_client_id: Optional[int] = None, _=Depends(require_admin)):
    rag.init_db()
    clients = rag.list_clients()

    rows_html = ""
    options_html = ""
    for c in clients:
        name = html.escape(c["name"])
        bot = html.escape(c["bot_name"])
        disc = html.escape(c["max_discount"])
        options_html += f'<option value="{c["id"]}" {"selected" if test_client_id == c["id"] else ""}>{c["id"]} - {name}</option>'
        rows_html += f"""
        <tr>
          <td>{c["id"]}</td>
          <td><b>{name}</b><br><small style="color:#666">{html.escape(c["website_url"])}</small></td>
          <td>{bot}</td>
          <td>{disc}</td>
          <td>{c["chunk_count"]}</td>
          <td>
            <a href="/demo?client_id={c["id"]}">Demo Call</a> |
            <form method="post" action="/admin/clients/{c["id"]}/delete" style="display:inline" onsubmit="return confirm('Delete {name}?');">
              <button type="submit" style="color:#b91c1c;background:none;border:none;cursor:pointer;padding:0;">Delete</button>
            </form>
          </td>
        </tr>
        """

    search_html = ""
    if q and test_client_id:
        try:
            hits = rag.search_knowledge(test_client_id, q, top_k=4)
            if hits:
                items = "".join(
                    f"<li><b>Score {h['score']}</b> — {html.escape(h['content'])}</li>" for h in hits
                )
                search_html = f"<ul>{items}</ul>"
            else:
                search_html = "<p>No chunks found for that client.</p>"
        except Exception as e:
            search_html = f"<p style='color:#b91c1c;'>Error: {html.escape(str(e))}</p>"

    banner = f'<div style="background:#dcfce7;padding:10px 14px;border-radius:6px;margin-bottom:18px;">{html.escape(msg)}</div>' if msg else ""

    return f"""
    <html>
      <head>
        <title>DeskVoice Admin & RAG</title>
        <style>
          body {{ font-family: system-ui, sans-serif; max-width: 960px; margin: 32px auto; padding: 0 16px; line-height: 1.5; color: #111; }}
          .card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 18px; margin-bottom: 20px; }}
          input, textarea, select {{ width: 100%; padding: 8px; margin: 6px 0 12px; border: 1px solid #d1d5db; border-radius: 6px; box-sizing: border-box; }}
          button.primary {{ background: #111; color: #fff; border: none; padding: 9px 16px; border-radius: 6px; cursor: pointer; }}
          table {{ width: 100%; border-collapse: collapse; }}
          th, td {{ text-align: left; padding: 8px; border-bottom: 1px solid #eee; vertical-align: top; }}
        </style>
      </head>
      <body>
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <h2>DeskVoice Admin & Knowledge Base</h2>
          <a href="/demo">Go to Voice Demo →</a>
        </div>
        {banner}

        <div class="card">
          <h3>1. Clients</h3>
          <table>
            <tr><th>ID</th><th>Business</th><th>Bot</th><th>Max Disc.</th><th>RAG Chunks</th><th>Actions</th></tr>
            {rows_html or '<tr><td colspan="6" style="color:#666;">No clients yet. Add one below.</td></tr>'}
          </table>
        </div>

        <div class="card">
          <h3>2. Add New Client</h3>
          <form method="post" action="/admin/clients">
            <label>Business Name *</label><input name="name" required placeholder="e.g., Apex Interiors">
            <label>Website URL</label><input name="website_url" placeholder="https://example.com">
            <label>AI Bot Name</label><input name="bot_name" value="Aarav">
            <label>Goal</label><input name="goal" value="Qualify the lead, answer questions, and ask for a callback slot">
            <label>Max Discount Guardrail</label><input name="max_discount" value="5%">
            <label>Chatwoot Account ID (optional, for later)</label><input name="chatwoot_account_id" type="number" placeholder="e.g., 2">
            <label>Chatwoot Website Token (optional, for later)</label><input name="chatwoot_website_token" placeholder="Paste later">
            <button class="primary" type="submit">Create Client</button>
          </form>
        </div>

        <div class="card">
          <h3>3. Add Knowledge (RAG) to a Client</h3>
          <form method="post" action="/admin/knowledge" enctype="multipart/form-data">
            <label>Select Client *</label>
            <select name="client_id" required>{options_html}</select>
            <label>Option A: Paste Text / Pricing / FAQs</label>
            <textarea name="raw_text" rows="5" placeholder="Paste services, pricing, warranty terms, office timings..."></textarea>
            <label>Option B: Upload PDF</label>
            <input type="file" name="pdf_file" accept=".pdf">
            <label>Option C: Scrape a Public Website Page URL</label>
            <input name="scrape_url" placeholder="https://example.com/pricing">
            <button class="primary" type="submit">Embed & Save to pgvector</button>
          </form>
        </div>

        <div class="card">
          <h3>4. Test RAG Search</h3>
          <form method="get" action="/admin">
            <label>Select Client</label>
            <select name="test_client_id">{options_html}</select>
            <label>Ask a sample question</label>
            <input name="q" value="{html.escape(q)}" placeholder="e.g., What is your warranty or price?">
            <button class="primary" type="submit">Search Chunks</button>
          </form>
          {search_html}
        </div>
      </body>
    </html>
    """


@app.post("/admin/clients")
def create_client_route(
    name: str = Form(...),
    website_url: str = Form(""),
    bot_name: str = Form("Assistant"),
    goal: str = Form("Qualify the lead and book a meeting"),
    max_discount: str = Form("5%"),
    chatwoot_account_id: str = Form(""),
    chatwoot_website_token: str = Form(""),
    _=Depends(require_admin),
):
    acct_id = int(chatwoot_account_id) if chatwoot_account_id.strip().isdigit() else None
    cid = rag.create_client(name, website_url, bot_name, goal, max_discount, acct_id, chatwoot_website_token)
    return RedirectResponse(f"/admin?msg={quote_plus(f'Created client #{cid}: {name}')}", status_code=303)


@app.post("/admin/clients/{client_id}/delete")
def delete_client_route(client_id: int, _=Depends(require_admin)):
    rag.delete_client(client_id)
    return RedirectResponse(f"/admin?msg={quote_plus(f'Deleted client #{client_id}')}", status_code=303)


@app.post("/admin/knowledge")
async def add_knowledge_route(
    client_id: int = Form(...),
    raw_text: str = Form(""),
    scrape_url: str = Form(""),
    pdf_file: Optional[UploadFile] = File(None),
    _=Depends(require_admin),
):
    combined = raw_text.strip()
    if pdf_file and pdf_file.filename:
        pdf_bytes = await pdf_file.read()
        if pdf_bytes:
            combined += "\n" + rag.extract_pdf_text(pdf_bytes)
    if scrape_url.strip():
        try:
            combined += "\n" + rag.scrape_url_text(scrape_url.strip())
        except Exception as e:
            return RedirectResponse(f"/admin?msg={quote_plus(f'URL scrape failed: {e}')}", status_code=303)

    if not combined.strip():
        return RedirectResponse(f"/admin?msg={quote_plus('Please paste text, upload a PDF, or enter a URL.')}", status_code=303)

    try:
        count = rag.add_knowledge(client_id, combined)
        return RedirectResponse(f"/admin?msg={quote_plus(f'Embedded and saved {count} RAG chunks for client #{client_id}.')}", status_code=303)
    except Exception as e:
        return RedirectResponse(f"/admin?msg={quote_plus(f'Embedding error: {e}')}", status_code=303)


@app.get("/api/token")
def get_livekit_token(client_id: int = 0, name: str = "Guest"):
    room = f"dv-client-{client_id}-{uuid.uuid4().hex[:8]}"
    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(f"{name}-{uuid.uuid4().hex[:4]}")
        .with_grants(api.VideoGrants(room_join=True, room=room))
    )
    return {"token": token.to_jwt(), "url": LIVEKIT_URL, "room": room}


@app.get("/demo", response_class=HTMLResponse)
def demo_page(client_id: Optional[int] = None):
    rag.init_db()
    clients = rag.list_clients()
    options_html = "".join(
        f'<option value="{c["id"]}" {"selected" if client_id == c["id"] else ""}>{html.escape(c["name"])} ({c["chunk_count"]} chunks)</option>'
        for c in clients
    )

    return f"""
    <html>
      <head>
        <title>DeskVoice Live Voice Demo</title>
        <script src="https://cdn.jsdelivr.net/npm/livekit-client/dist/livekit-client.umd.min.js"></script>
        <style>
          body {{ font-family: system-ui, sans-serif; max-width: 520px; margin: 48px auto; padding: 0 16px; line-height: 1.6; color: #111; }}
          .card {{ border: 1px solid #e5e7eb; border-radius: 10px; padding: 24px; }}
          input, select {{ width: 100%; padding: 9px; margin: 6px 0 14px; border: 1px solid #d1d5db; border-radius: 6px; box-sizing: border-box; }}
          button {{ padding: 11px 18px; border: none; border-radius: 6px; font-size: 15px; cursor: pointer; }}
          #startBtn {{ background: #2563eb; color: #fff; }}
          #stopBtn {{ background: #dc2626; color: #fff; display: none; }}
          #status {{ margin-top: 14px; font-weight: 500; color: #374151; }}
        </style>
      </head>
      <body>
        <div class="card">
          <h2 style="margin-top:0;">DeskVoice Live Hinglish Demo</h2>
          <label>Select Client Workspace</label>
          <select id="clientSelect">{options_html or '<option value="0">Default Demo (no clients yet)</option>'}</select>
          <label>Your Name (Caller)</label>
          <input id="callerName" value="Guest">
          <button id="startBtn" onclick="startCall()">Start Voice Call</button>
          <button id="stopBtn" onclick="stopCall()">End Call</button>
          <div id="status">Idle</div>
          <div id="audioContainer"></div>
          <p style="margin-top:20px;font-size:13px;"><a href="/admin">← Manage Clients & RAG</a></p>
        </div>

        <script>
          let room = null;
          function setStatus(txt) {{ document.getElementById('status').innerText = txt; }}

          async function startCall() {{
            const clientId = document.getElementById('clientSelect').value;
            const name = document.getElementById('callerName').value || 'Guest';
            setStatus('Fetching room token...');
            try {{
              const res = await fetch(`/api/token?client_id=${{encodeURIComponent(clientId)}}&name=${{encodeURIComponent(name)}}`);
              const data = await res.json();

              room = new LivekitClient.Room({{ adaptiveStream: true }});
              room.on(LivekitClient.RoomEvent.TrackSubscribed, (track) => {{
                if (track.kind === LivekitClient.Track.Kind.Audio) {{
                  const el = track.attach();
                  document.getElementById('audioContainer').appendChild(el);
                }}
              }});
              room.on(LivekitClient.RoomEvent.Disconnected, () => {{
                setStatus('Call ended');
                document.getElementById('startBtn').style.display = 'inline-block';
                document.getElementById('stopBtn').style.display = 'none';
              }});

              setStatus('Connecting to LiveKit...');
              await room.connect(data.url, data.token);
              await room.startAudio();
              await room.localParticipant.setMicrophoneEnabled(true);

              setStatus('Connected — speak in Hinglish now! (Room: ' + data.room + ')');
              document.getElementById('startBtn').style.display = 'none';
              document.getElementById('stopBtn').style.display = 'inline-block';
            }} catch (err) {{
              setStatus('Error: ' + err.message);
              console.error(err);
            }}
          }}

          async function stopCall() {{
            if (room) {{
              await room.disconnect();
              room = null;
            }}
            document.getElementById('audioContainer').innerHTML = '';
            document.getElementById('startBtn').style.display = 'inline-block';
            document.getElementById('stopBtn').style.display = 'none';
            setStatus('Call ended');
          }}
        </script>
      </body>
    </html>
    """
