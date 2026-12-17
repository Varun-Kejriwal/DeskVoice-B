import html
import json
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
CHATWOOT_URL = os.getenv("CHATWOOT_URL", "https://dv.getaxonic.com").rstrip("/")
USD_INR_RATE = float(os.getenv("USD_INR_RATE", "92.35"))

VOICE_OPTIONS = ["", "Aoede", "Puck", "Charon", "Kore", "Fenrir", "Leda", "Orus", "Zephyr"]


def require_admin(credentials: HTTPBasicCredentials = Depends(security)):
    if not ADMIN_PASSWORD:
        raise HTTPException(
            status_code=503,
            detail="Set ADMIN_PASSWORD in Coolify Environment Variables to unlock /admin.",
        )
    if not secrets.compare_digest(credentials.password, ADMIN_PASSWORD):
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
          <li><b>Chatwoot URL:</b> {html.escape(CHATWOOT_URL)}</li>
        </ul>
        <p style="margin-top: 24px;">
          <a href="/admin" style="padding: 10px 16px; background: #111; color: #fff; text-decoration: none; border-radius: 6px; margin-right: 10px;">Open Admin &amp; RAG</a>
          <a href="/demo" style="padding: 10px 16px; background: #2563eb; color: #fff; text-decoration: none; border-radius: 6px;">Open Voice Demo</a>
        </p>
      </body>
    </html>
    """


@app.get("/admin", response_class=HTMLResponse)
def admin_page(
    msg: str = "",
    q: str = "",
    client_id: Optional[int] = None,
    edit_id: Optional[int] = None,
    _=Depends(require_admin),
):
    rag.init_db()
    clients = rag.list_clients()
    selected_id = client_id or (clients[0]["id"] if clients else None)
    edit_client = rag.get_client(edit_id) if edit_id else None

    rows_html = ""
    options_html = ""
    for c in clients:
        name = html.escape(c["name"])
        sel = "selected" if selected_id == c["id"] else ""
        options_html += f'<option value="{c["id"]}" {sel}>{c["id"]} - {name}</option>'
        cw_badge = "Linked" if c["chatwoot_website_token"] else "—"
        rows_html += f"""
        <tr>
          <td>{c["id"]}</td>
          <td><b>{name}</b><br><small style="color:#666">{html.escape(c["website_url"])}</small></td>
          <td>{html.escape(c["bot_name"])}<br><small style="color:#666">{html.escape(c["voice_name"] or "default")} / {html.escape(c["language_code"] or "auto")}</small></td>
          <td>{html.escape(c["max_discount"])}</td>
          <td>{c["faq_count"]} FAQs<br>{c["chunk_count"]} chunks</td>
          <td>{cw_badge}</td>
          <td>
            <a href="/admin?client_id={c["id"]}">Manage</a> |
            <a href="/admin?client_id={c["id"]}&edit_id={c["id"]}">Edit</a> |
            <a href="/demo?client_id={c["id"]}">Demo Call</a> |
            <form method="post" action="/admin/clients/{c["id"]}/delete" style="display:inline" onsubmit="return confirm('Delete {name}?');">
              <button type="submit" class="link-danger">Delete</button>
            </form>
          </td>
        </tr>
        """

    form_action = f"/admin/clients/{edit_client['id']}/update" if edit_client else "/admin/clients"
    form_title = f"Edit Client #{edit_client['id']}: {html.escape(edit_client['name'])}" if edit_client else "Add New Client"
    ev = edit_client or {}
    voice_opts = "".join(
        f'<option value="{v}" {"selected" if (ev.get("voice_name") or "") == v else ""}>{v or "Default (env GEMINI_VOICE)"}</option>'
        for v in VOICE_OPTIONS
    )

    faqs_html = ""
    sources_html = ""
    unlinked_html = ""
    if selected_id:
        for f in rag.list_faqs(selected_id):
            faqs_html += f"""
            <tr>
              <td><b>{html.escape(f["question"])}</b></td>
              <td>{html.escape(f["answer"])}</td>
              <td><small>{html.escape(f["tags"])}</small></td>
              <td>
                <form method="post" action="/admin/faqs/{f["id"]}/delete" style="display:inline">
                  <input type="hidden" name="client_id" value="{selected_id}">
                  <button type="submit" class="link-danger">Delete</button>
                </form>
              </td>
            </tr>
            """
        for s in rag.list_sources(selected_id):
            sources_html += f"""
            <tr>
              <td>{html.escape(s["source_type"])}</td>
              <td><b>{html.escape(s["title"])}</b><br><small style="color:#666">{html.escape(s["source_ref"])}</small></td>
              <td>{s["chunk_count"]}</td>
              <td>
                <form method="post" action="/admin/sources/{s["id"]}/delete" style="display:inline">
                  <input type="hidden" name="client_id" value="{selected_id}">
                  <button type="submit" class="link-danger">Delete</button>
                </form>
              </td>
            </tr>
            """
        unlinked_cnt = rag.count_unlinked_chunks(selected_id)
        if unlinked_cnt > 0:
            unlinked_html = f"""
            <div style="background:#fef3c7;padding:10px 12px;border-radius:6px;margin-bottom:10px;display:flex;justify-content:space-between;align-items:center;">
              <span><b>{unlinked_cnt} legacy chunks</b> from before the upgrade (e.g., noisy scraped HTML) are stored without a source.</span>
              <form method="post" action="/admin/clients/{selected_id}/clear-legacy-chunks" style="margin:0;">
                <button type="submit" class="secondary">Clear Legacy Chunks</button>
              </form>
            </div>
            """

    gap_rows = ""
    for g in rag.list_unanswered(selected_id):
        gap_rows += f"""
        <tr>
          <td>{html.escape(g["client_name"])}<br><small style="color:#666">{html.escape(g["channel"])} · score {g["top_score"]}</small></td>
          <td><b>{html.escape(g["question"])}</b></td>
          <td>
            <form method="post" action="/admin/gaps/{g["id"]}/approve" style="display:flex;gap:6px;align-items:center;margin:0;">
              <input name="answer" required placeholder="Exact verified answer..." style="margin:0;flex:1;">
              <button type="submit" class="primary" style="padding:7px 10px;white-space:nowrap;">Approve FAQ</button>
            </form>
          </td>
          <td>
            <form method="post" action="/admin/gaps/{g["id"]}/dismiss" style="margin:0;">
              <input type="hidden" name="client_id" value="{selected_id or ''}">
              <button type="submit" class="link-danger">Dismiss</button>
            </form>
          </td>
        </tr>
        """

    search_html = ""
    if q and selected_id:
        try:
            res = rag.search_hybrid(selected_id, q, top_k=4, faq_k=3, log_gap=False, channel="admin_test")
            f_items = "".join(
                f"<li><b>[FAQ] cosine {f['cosine']} | rrf {f['rrf']}</b> — <b>{html.escape(f['question'])}</b>: {html.escape(f['answer'])}</li>"
                for f in res["faqs"]
            )
            c_items = "".join(
                f"<li><b>[CHUNK] cosine {c['cosine']} | rrf {c['rrf']}</b> — {html.escape(c['content'])}</li>"
                for c in res["chunks"]
            )
            search_html = f"<p><small>Top cosine score: <b>{res['best_score']}</b> (gap queue triggers below {rag.GAP_THRESHOLD})</small></p><ul>{f_items}{c_items or '<li>No chunks matched.</li>'}</ul>"
        except Exception as e:
            search_html = f"<p style='color:#b91c1c;'>Error: {html.escape(str(e))}</p>"

    call_rows = ""
    for l in rag.list_call_logs(20):
        est_inr = l["est_llm_usd"] * USD_INR_RATE
        tok_str = f"in:{l['input_audio_tokens']}a/{l['input_text_tokens']}t (cache {l['input_cached_tokens']}) · out:{l['output_audio_tokens']}a/{l['output_text_tokens']}t"
        transcript_preview = html.escape(l["transcript"] or "(no transcript captured)")
        call_rows += f"""
        <tr>
          <td><b>{html.escape(l["client_name"])}</b><br><small style="color:#666">{html.escape(l["caller_name"])}</small></td>
          <td>{l["duration_sec"]}s<br><small style="color:#666">{html.escape(l["model_name"])}</small></td>
          <td><b>${l["est_llm_usd"]:.4f}</b> (~₹{est_inr:.2f})<br><small style="color:#666">{tok_str}</small></td>
          <td><details><summary style="cursor:pointer;">Transcript</summary><pre style="white-space:pre-wrap;font-size:12px;background:#f9fafb;padding:8px;border-radius:6px;">{transcript_preview}</pre></details></td>
        </tr>
        """

    banner = f'<div style="background:#dcfce7;padding:10px 14px;border-radius:6px;margin-bottom:18px;">{html.escape(msg)}</div>' if msg else ""

    return f"""
    <html>
      <head>
        <title>DeskVoice Admin &amp; RAG</title>
        <style>
          body {{ font-family: system-ui, sans-serif; max-width: 1080px; margin: 28px auto; padding: 0 16px; line-height: 1.5; color: #111; }}
          .card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 18px; margin-bottom: 20px; }}
          input, textarea, select {{ width: 100%; padding: 8px; margin: 5px 0 12px; border: 1px solid #d1d5db; border-radius: 6px; box-sizing: border-box; font-family: inherit; }}
          .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
          button.primary {{ background: #111; color: #fff; border: none; padding: 9px 16px; border-radius: 6px; cursor: pointer; }}
          button.secondary {{ background: #fff; color: #111; border: 1px solid #d1d5db; padding: 6px 12px; border-radius: 6px; cursor: pointer; }}
          button.link-danger {{ color: #b91c1c; background: none; border: none; cursor: pointer; padding: 0; font-size: inherit; }}
          table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
          th, td {{ text-align: left; padding: 8px; border-bottom: 1px solid #eee; vertical-align: top; }}
        </style>
      </head>
      <body>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
          <h2 style="margin:0;">DeskVoice Admin, RAG &amp; Cost Tracker</h2>
          <div>
            <a href="/demo{f'?client_id={selected_id}' if selected_id else ''}" style="padding:8px 14px;background:#2563eb;color:#fff;text-decoration:none;border-radius:6px;">Open Voice + Chat Demo →</a>
          </div>
        </div>
        {banner}

        <div class="card">
          <h3>1. Clients</h3>
          <table>
            <tr><th>ID</th><th>Business</th><th>Bot / Voice / Lang</th><th>Max Disc.</th><th>Knowledge</th><th>Chatwoot</th><th>Actions</th></tr>
            {rows_html or '<tr><td colspan="7" style="color:#666;">No clients yet. Add one below.</td></tr>'}
          </table>
        </div>

        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <h3 style="margin-top:0;">2. {form_title}</h3>
            {f'<a href="/admin?client_id={selected_id or ""}">Cancel Edit</a>' if edit_client else ''}
          </div>
          <form method="post" action="{form_action}">
            <div class="grid2">
              <div><label>Business Name *</label><input name="name" required value="{html.escape(ev.get('name', ''))}" placeholder="e.g., Elevique"></div>
              <div><label>Website URL</label><input name="website_url" value="{html.escape(ev.get('website_url', ''))}" placeholder="https://elevique.in"></div>
              <div><label>AI Bot Name</label><input name="bot_name" value="{html.escape(ev.get('bot_name', 'Aarav'))}"></div>
              <div><label>Max Discount Guardrail</label><input name="max_discount" value="{html.escape(ev.get('max_discount', '5%'))}"></div>
              <div><label>Gemini Voice</label><select name="voice_name">{voice_opts}</select></div>
              <div><label>Language Locale (BCP-47, blank = auto)</label><input name="language_code" value="{html.escape(ev.get('language_code', ''))}" placeholder="en-IN or hi-IN or leave blank"></div>
            </div>
            <label>Goal</label>
            <input name="goal" value="{html.escape(ev.get('goal', 'Qualify the lead, answer questions, and ask for a callback slot'))}">
            <label>Pronunciation Notes (Brand names, acronyms, currency)</label>
            <textarea name="pronunciation_notes" rows="2" placeholder='e.g., Elevique is pronounced "el-uh-veek" (rhymes with "speak"), NOT "elevick-you". Say "ay-eye" for AI. Say numbers in full words.'>{html.escape(ev.get('pronunciation_notes', ''))}</textarea>
            <div class="grid2">
              <div><label>Chatwoot Account ID (optional)</label><input name="chatwoot_account_id" type="number" value="{ev.get('chatwoot_account_id') or ''}" placeholder="e.g., 2"></div>
              <div><label>Chatwoot Website Token (loads live chat widget on /demo)</label><input name="chatwoot_website_token" value="{html.escape(ev.get('chatwoot_website_token', ''))}" placeholder="Paste token from Chatwoot Website Inbox"></div>
            </div>
            <button class="primary" type="submit">{'Save Client Changes' if edit_client else 'Create Client'}</button>
          </form>
        </div>

        <div class="card">
          <h3>3. Curated FAQs (Priority Over Scraped Text)</h3>
          <form method="post" action="/admin/faqs">
            <label>Client *</label><select name="client_id" required>{options_html}</select>
            <div class="grid2">
              <div><label>Question *</label><input name="question" required placeholder="e.g., How many brands has Elevique served?"></div>
              <div><label>Tags (optional)</label><input name="tags" placeholder="stats, pricing, process"></div>
            </div>
            <label>Verified Answer *</label>
            <textarea name="answer" rows="2" required placeholder="Paste the exact verified answer you want spoken."></textarea>
            <button class="primary" type="submit">Save Curated FAQ</button>
          </form>
          <table style="margin-top:14px;">
            <tr><th>Question</th><th>Verified Answer</th><th>Tags</th><th></th></tr>
            {faqs_html or '<tr><td colspan="4" style="color:#666;">No FAQs yet for selected client.</td></tr>'}
          </table>
        </div>

        <div class="card">
          <h3>4. Knowledge Sources (URL / PDF / Text)</h3>
          {unlinked_html}
          <form method="post" action="/admin/knowledge" enctype="multipart/form-data">
            <div class="grid2">
              <div><label>Select Client *</label><select name="client_id" required>{options_html}</select></div>
              <div><label>Source Title *</label><input name="source_title" required placeholder="e.g., Elevique Pricing Notes"></div>
            </div>
            <label>Option A: Paste Text</label>
            <textarea name="raw_text" rows="4" placeholder="Paste clean services, pricing, warranty terms..."></textarea>
            <div class="grid2">
              <div><label>Option B: Upload PDF</label><input type="file" name="pdf_file" accept=".pdf"></div>
              <div><label>Option C: Scrape Public URL</label><input name="scrape_url" placeholder="https://example.com/pricing"></div>
            </div>
            <button class="primary" type="submit">Embed &amp; Save Source</button>
          </form>
          <table style="margin-top:14px;">
            <tr><th>Type</th><th>Title / Ref</th><th>Chunks</th><th></th></tr>
            {sources_html or '<tr><td colspan="4" style="color:#666;">No tracked sources yet for selected client.</td></tr>'}
          </table>
        </div>

        <div class="card">
          <h3>5. Unanswered Questions Queue (&ldquo;Smart FAQs&rdquo;)</h3>
          <table>
            <tr><th>Client / Score</th><th>Question Asked</th><th>1-Click Approve as FAQ</th><th></th></tr>
            {gap_rows or '<tr><td colspan="4" style="color:#666;">No unanswered questions yet — weak voice-call queries appear here automatically.</td></tr>'}
          </table>
        </div>

        <div class="card">
          <h3>6. Test Hybrid RAG Search (FAQ + Full-Text + Vector RRF)</h3>
          <form method="get" action="/admin">
            <div class="grid2">
              <div><label>Select Client</label><select name="client_id">{options_html}</select></div>
              <div><label>Ask a sample question</label><input name="q" value="{html.escape(q)}" placeholder="e.g., What does Elevique do?"></div>
            </div>
            <button class="primary" type="submit">Run Hybrid Search</button>
          </form>
          {search_html}
        </div>

        <div class="card">
          <h3>7. Recent Demo Calls &amp; Estimated Gemini LLM Cost (at ₹{USD_INR_RATE:.2f}/USD)</h3>
          <p style="font-size:12px;color:#666;margin-top:0;">Shows estimated paid-tier Gemini Live API list cost only (excludes LiveKit Cloud overage &amp; Indian SIP carrier fee). Free-tier testing costs $0.</p>
          <table>
            <tr><th>Client / Caller</th><th>Duration / Model</th><th>Est. LLM Cost &amp; Tokens</th><th>Details</th></tr>
            {call_rows or '<tr><td colspan="4" style="color:#666;">No calls logged yet — finish a call on /demo to see duration, tokens, transcript, and cost here.</td></tr>'}
          </table>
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
    pronunciation_notes: str = Form(""),
    voice_name: str = Form(""),
    language_code: str = Form(""),
    chatwoot_account_id: str = Form(""),
    chatwoot_website_token: str = Form(""),
    _=Depends(require_admin),
):
    acct_id = int(chatwoot_account_id) if chatwoot_account_id.strip().isdigit() else None
    cid = rag.create_client(
        name, website_url, bot_name, goal, max_discount,
        pronunciation_notes, voice_name, language_code, acct_id, chatwoot_website_token,
    )
    return RedirectResponse(f"/admin?client_id={cid}&msg={quote_plus(f'Created client #{cid}: {name}')}", status_code=303)


@app.post("/admin/clients/{client_id}/update")
def update_client_route(
    client_id: int,
    name: str = Form(...),
    website_url: str = Form(""),
    bot_name: str = Form("Assistant"),
    goal: str = Form("Qualify the lead and book a meeting"),
    max_discount: str = Form("5%"),
    pronunciation_notes: str = Form(""),
    voice_name: str = Form(""),
    language_code: str = Form(""),
    chatwoot_account_id: str = Form(""),
    chatwoot_website_token: str = Form(""),
    _=Depends(require_admin),
):
    acct_id = int(chatwoot_account_id) if chatwoot_account_id.strip().isdigit() else None
    rag.update_client(
        client_id, name, website_url, bot_name, goal, max_discount,
        pronunciation_notes, voice_name, language_code, acct_id, chatwoot_website_token,
    )
    return RedirectResponse(f"/admin?client_id={client_id}&msg={quote_plus(f'Updated client #{client_id}: {name}')}", status_code=303)


@app.post("/admin/clients/{client_id}/delete")
def delete_client_route(client_id: int, _=Depends(require_admin)):
    rag.delete_client(client_id)
    return RedirectResponse(f"/admin?msg={quote_plus(f'Deleted client #{client_id}')}", status_code=303)


@app.post("/admin/clients/{client_id}/clear-legacy-chunks")
def clear_legacy_route(client_id: int, _=Depends(require_admin)):
    deleted = rag.delete_unlinked_chunks(client_id)
    return RedirectResponse(f"/admin?client_id={client_id}&msg={quote_plus(f'Cleared {deleted} legacy chunks.')}", status_code=303)


@app.post("/admin/faqs")
def add_faq_route(
    client_id: int = Form(...),
    question: str = Form(...),
    answer: str = Form(...),
    tags: str = Form(""),
    _=Depends(require_admin),
):
    rag.add_faq(client_id, question, answer, tags)
    return RedirectResponse(f"/admin?client_id={client_id}&msg={quote_plus('Saved curated FAQ.')}", status_code=303)


@app.post("/admin/faqs/{faq_id}/delete")
def delete_faq_route(faq_id: int, client_id: int = Form(0), _=Depends(require_admin)):
    rag.delete_faq(faq_id)
    return RedirectResponse(f"/admin?client_id={client_id}&msg={quote_plus('Deleted FAQ.')}", status_code=303)


@app.post("/admin/sources/{source_id}/delete")
def delete_source_route(source_id: int, client_id: int = Form(0), _=Depends(require_admin)):
    rag.delete_source(source_id)
    return RedirectResponse(f"/admin?client_id={client_id}&msg={quote_plus('Deleted source and its chunks.')}", status_code=303)


@app.post("/admin/gaps/{gap_id}/approve")
def approve_gap_route(gap_id: int, answer: str = Form(...), _=Depends(require_admin)):
    fid = rag.approve_unanswered(gap_id, answer)
    msg = f"Approved as FAQ #{fid}." if fid else "Gap entry not found."
    return RedirectResponse(f"/admin?msg={quote_plus(msg)}", status_code=303)


@app.post("/admin/gaps/{gap_id}/dismiss")
def dismiss_gap_route(gap_id: int, client_id: str = Form(""), _=Depends(require_admin)):
    rag.dismiss_unanswered(gap_id)
    qs = f"client_id={client_id}&" if client_id.isdigit() else ""
    return RedirectResponse(f"/admin?{qs}msg={quote_plus('Dismissed question.')}", status_code=303)


@app.post("/admin/knowledge")
async def add_knowledge_route(
    client_id: int = Form(...),
    source_title: str = Form("Manual Knowledge"),
    raw_text: str = Form(""),
    scrape_url: str = Form(""),
    pdf_file: Optional[UploadFile] = File(None),
    _=Depends(require_admin),
):
    combined = raw_text.strip()
    source_type = "manual_text"
    source_ref = ""

    if pdf_file and pdf_file.filename:
        pdf_bytes = await pdf_file.read()
        if pdf_bytes:
            combined += "\n" + rag.extract_pdf_text(pdf_bytes)
            source_type = "pdf"
            source_ref = pdf_file.filename
    if scrape_url.strip():
        try:
            combined += "\n" + rag.scrape_url_text(scrape_url.strip())
            source_type = "url"
            source_ref = scrape_url.strip()
        except Exception as e:
            return RedirectResponse(f"/admin?client_id={client_id}&msg={quote_plus(f'URL scrape failed: {e}')}", status_code=303)

    if not combined.strip():
        return RedirectResponse(f"/admin?client_id={client_id}&msg={quote_plus('Please paste text, upload a PDF, or enter a URL.')}", status_code=303)

    try:
        sid, count = rag.add_knowledge_source(client_id, source_type, source_title, source_ref, combined)
        return RedirectResponse(
            f"/admin?client_id={client_id}&msg={quote_plus(f'Saved source #{sid} ({count} chunks).')}",
            status_code=303,
        )
    except Exception as e:
        return RedirectResponse(f"/admin?client_id={client_id}&msg={quote_plus(f'Embedding error: {e}')}", status_code=303)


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
    selected = next((c for c in clients if c["id"] == client_id), clients[0] if clients else None)
    selected_id = selected["id"] if selected else 0

    options_html = "".join(
        f'<option value="{c["id"]}" {"selected" if c["id"] == selected_id else ""}>{html.escape(c["name"])} ({c["faq_count"]} FAQs, {c["chunk_count"]} chunks)</option>'
        for c in clients
    )

    cw_token = (selected["chatwoot_website_token"] if selected else "") or ""
    if cw_token:
        chatwoot_block = f"""
        <script>
          window.chatwootSettings = {{ position: "right", type: "standard" }};
          (function(d,t) {{
            var BASE_URL = {json.dumps(CHATWOOT_URL)};
            var g = d.createElement(t), s = d.getElementsByTagName(t)[0];
            g.src = BASE_URL + "/packs/js/sdk.js";
            g.defer = true;
            g.async = true;
            s.parentNode.insertBefore(g, s);
            g.onload = function() {{
              window.chatwootSDK.run({{
                websiteToken: {json.dumps(cw_token)},
                baseUrl: BASE_URL
              }});
            }};
          }})(document, "script");
        </script>
        """
        cw_note = "Chatwoot live chat widget loaded for this client (bottom-right)."
    else:
        chatwoot_block = ""
        cw_note = "No Chatwoot website token added for this client yet (add it in /admin to show the live chat bubble here)."

    return f"""
    <html>
      <head>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>DeskVoice Web Call Demo</title>
        <script src="https://cdn.jsdelivr.net/npm/livekit-client/dist/livekit-client.umd.min.js"></script>
        <style>
          body {{ font-family: system-ui, -apple-system, sans-serif; background: #0b0f17; color: #f3f4f6; margin: 0; padding: 24px 16px; }}
          .wrap {{ max-width: 780px; margin: 0 auto; display: grid; gap: 18px; }}
          .card {{ background: #131a26; border: 1px solid #243045; border-radius: 14px; padding: 22px; }}
          .top {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }}
          h2 {{ margin: 0; font-size: 20px; font-weight: 600; }}
          a {{ color: #93c5fd; text-decoration: none; font-size: 13px; }}
          label {{ display: block; font-size: 12px; color: #9ca3af; margin-bottom: 5px; }}
          input, select {{ width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid #2d3b54; background: #0b0f17; color: #f9fafb; box-sizing: border-box; margin-bottom: 12px; }}
          .orb-box {{ display: flex; flex-direction: column; align-items: center; padding: 20px 0 10px; }}
          .orb {{ width: 96px; height: 96px; border-radius: 50%; background: radial-gradient(circle at 35% 35%, #60a5fa, #1d4ed8); transition: transform 0.2s, background 0.25s; }}
          .orb.listening {{ background: radial-gradient(circle at 35% 35%, #34d399, #059669); animation: pulse 1.6s infinite; }}
          .orb.speaking {{ background: radial-gradient(circle at 35% 35%, #a78bfa, #6d28d9); animation: pulse 1.1s infinite; transform: scale(1.06); }}
          .orb.error {{ background: radial-gradient(circle at 35% 35%, #f87171, #b91c1c); }}
          @keyframes pulse {{ 0% {{ box-shadow: 0 0 0 0 rgba(96,165,250,0.45); }} 70% {{ box-shadow: 0 0 0 22px rgba(96,165,250,0); }} 100% {{ box-shadow: 0 0 0 0 rgba(96,165,250,0); }} }}
          .status {{ margin-top: 14px; font-size: 15px; font-weight: 500; }}
          .timer {{ font-variant-numeric: tabular-nums; color: #9ca3af; font-size: 13px; margin-top: 4px; }}
          .diag {{ margin-top: 8px; font-size: 12px; color: #9ca3af; text-align: center; }}
          .btns {{ display: flex; justify-content: center; gap: 10px; margin-top: 16px; flex-wrap: wrap; }}
          button {{ padding: 10px 18px; border: none; border-radius: 999px; font-size: 14px; font-weight: 500; cursor: pointer; }}
          #startBtn {{ background: #2563eb; color: #fff; }}
          #muteBtn {{ background: #334155; color: #fff; display: none; }}
          #muteBtn.muted {{ background: #d97706; }}
          #stopBtn {{ background: #dc2626; color: #fff; display: none; }}
          #transcript {{ max-height: 280px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; }}
          .msg {{ padding: 8px 12px; border-radius: 10px; font-size: 14px; line-height: 1.4; max-width: 85%; }}
          .msg.user {{ background: #1e3a5f; align-self: flex-end; }}
          .msg.agent {{ background: #1f2937; align-self: flex-start; }}
          .msg small {{ display: block; font-size: 11px; color: #9ca3af; margin-bottom: 2px; }}
          .empty {{ color: #6b7280; font-size: 13px; }}
        </style>
      </head>
      <body>
        <div class="wrap">
          <div class="card">
            <div class="top">
              <h2>DeskVoice Web Call Demo</h2>
              <a href="/admin?client_id={selected_id}">Manage Clients, FAQs &amp; Costs →</a>
            </div>
            <div style="margin-top:16px;display:grid;grid-template-columns:1fr 1fr;gap:12px;">
              <div>
                <label>Client Workspace</label>
                <select id="clientSelect" onchange="window.location='/demo?client_id=' + this.value">{options_html or '<option value="0">Default Demo</option>'}</select>
              </div>
              <div>
                <label>Your Name (Caller)</label>
                <input id="callerName" value="Guest">
              </div>
            </div>

            <div class="orb-box">
              <div id="orb" class="orb"></div>
              <div id="status" class="status">Ready to call</div>
              <div id="timer" class="timer">00:00</div>
              <div id="diag" class="diag">Use headphones on laptop so speaker audio does not echo.</div>
            </div>

            <div class="btns">
              <button id="startBtn" onclick="startCall()">Start Voice Call</button>
              <button id="muteBtn" onclick="toggleMute()">Mute Mic</button>
              <button id="stopBtn" onclick="stopCall()">End Call</button>
            </div>
            <p style="text-align:center;font-size:12px;color:#64748b;margin:14px 0 0;">{html.escape(cw_note)}</p>
            <div id="audioContainer"></div>
          </div>

          <div class="card">
            <h3 style="margin:0 0 10px;font-size:15px;font-weight:600;">Live Transcript</h3>
            <div id="transcript"><div class="empty">Captions appear here during the call, and full logs + cost save to /admin when you hang up.</div></div>
          </div>
        </div>

        <script>
          let room = null;
          let isMuted = false;
          let callStart = null;
          let timerId = null;
          let joinCheckId = null;
          let localIdentity = '';
          const msgNodes = new Map();

          function setStatus(txt, orbState) {{
            document.getElementById('status').textContent = txt;
            document.getElementById('orb').className = 'orb' + (orbState ? ' ' + orbState : '');
          }}

          function setDiag(txt) {{
            document.getElementById('diag').textContent = txt;
          }}

          function formatTime(sec) {{
            return String(Math.floor(sec / 60)).padStart(2, '0') + ':' + String(sec % 60).padStart(2, '0');
          }}

          function appendTranscript(key, who, isUser, text, isFinal) {{
            const box = document.getElementById('transcript');
            const empty = box.querySelector('.empty');
            if (empty) empty.remove();
            let node = msgNodes.get(key);
            if (!node) {{
              node = document.createElement('div');
              node.className = 'msg ' + (isUser ? 'user' : 'agent');
              const label = document.createElement('small');
              label.textContent = who;
              const body = document.createElement('span');
              node.appendChild(label);
              node.appendChild(body);
              box.appendChild(node);
              msgNodes.set(key, node);
            }}
            node.querySelector('span').textContent = text;
            if (isFinal) msgNodes.delete(key);
            box.scrollTop = box.scrollHeight;
          }}

          function resetUI() {{
            if (timerId) {{ clearInterval(timerId); timerId = null; }}
            if (joinCheckId) {{ clearTimeout(joinCheckId); joinCheckId = null; }}
            document.getElementById('startBtn').style.display = 'inline-block';
            document.getElementById('muteBtn').style.display = 'none';
            document.getElementById('muteBtn').classList.remove('muted');
            document.getElementById('muteBtn').textContent = 'Mute Mic';
            document.getElementById('stopBtn').style.display = 'none';
            document.getElementById('audioContainer').innerHTML = '';
            isMuted = false;
          }}
                    async function startCall() {{
            if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {{
              const secureUrl = window.location.href.replace(/^http:/i, 'https:');
              const reason = !window.isSecureContext
                ? 'Microphone requires HTTPS. Open: ' + secureUrl
                : 'Microphone API unavailable (likely an iframe without allow="microphone" or an in-app browser). Open directly in Chrome or Safari.';
              setStatus('Mic blocked by browser context', 'error');
              setDiag(reason + ' [protocol=' + window.location.protocol + ', secure=' + window.isSecureContext + ', iframe=' + (window.self !== window.top) + ']');
              return;
            }}

            const clientId = document.getElementById('clientSelect').value;
            const name = document.getElementById('callerName').value || 'Guest';
            msgNodes.clear();
            document.getElementById('transcript').innerHTML = '';
            setStatus('Connecting...', '');
            setDiag('Requesting room token and microphone...');

            try {{
              const res = await fetch('/api/token?client_id=' + encodeURIComponent(clientId) + '&name=' + encodeURIComponent(name));
              if (!res.ok) throw new Error('Token HTTP ' + res.status);
              const data = await res.json();

              room = new LivekitClient.Room({{ adaptiveStream: true }});

              room.registerTextStreamHandler('lk.transcription', async (reader, participantInfo) => {{
                try {{
                  const text = (await reader.readAll() || '').trim();
                  if (!text) return;
                  const attrs = (reader.info && reader.info.attributes) || {{}};
                  const isFinal = attrs['lk.transcription_final'] === 'true';
                  const sender = (participantInfo && participantInfo.identity) || 'Speaker';
                  const isUser = sender === localIdentity;
                  const key = (attrs['lk.transcribed_track_id'] || sender) + ':' + (isFinal ? 'f' : 'i');
                  appendTranscript(key, isUser ? 'You' : 'AI Agent', isUser, text, isFinal);
                }} catch (e) {{
                  console.warn('Transcript stream error:', e);
                }}
              }});

              room.on(LivekitClient.RoomEvent.MediaDevicesError, (err) => {{
                setDiag('Mic device error: ' + err.message);
              }});

              room.on(LivekitClient.RoomEvent.TrackSubscribed, (track) => {{
                if (track.kind === LivekitClient.Track.Kind.Audio) {{
                  const el = track.attach();
                  el.autoplay = true;
                  document.getElementById('audioContainer').appendChild(el);
                  setDiag('Agent audio connected — room: ' + data.room);
                }}
              }});

              room.on(LivekitClient.RoomEvent.ActiveSpeakersChanged, (speakers) => {{
                const agentSpeaking = speakers.some(s => s.identity !== localIdentity);
                const userSpeaking = speakers.some(s => s.identity === localIdentity);
                if (agentSpeaking) setStatus('AI is speaking...', 'speaking');
                else if (userSpeaking) setStatus('Listening to you...', 'listening');
                else setStatus(isMuted ? 'Mic muted' : 'Connected — speak now', isMuted ? '' : 'listening');
              }});

              room.on(LivekitClient.RoomEvent.Disconnected, () => {{
                setStatus('Call ended — log & cost saved to /admin', '');
                resetUI();
              }});

              await room.connect(data.url, data.token);
              localIdentity = room.localParticipant.identity;
              await room.startAudio();
              await room.localParticipant.setMicrophoneEnabled(true, {{
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true,
              }});
              await startMicMeter();

              callStart = Date.now();
              document.getElementById('timer').textContent = '00:00';
              timerId = setInterval(() => {{
                document.getElementById('timer').textContent = formatTime(Math.floor((Date.now() - callStart) / 1000));
              }}, 1000);

              setStatus('Connected — speak now', 'listening');
              setDiag('Mic active | Room: ' + data.room);
              document.getElementById('startBtn').style.display = 'none';
              document.getElementById('muteBtn').style.display = 'inline-block';
              document.getElementById('stopBtn').style.display = 'inline-block';
              document.getElementById('textTestRow').style.display = 'flex';

              joinCheckId = setTimeout(() => {{
                if (room && room.remoteParticipants.size === 0) {{
                  setDiag('Warning: AI worker did not join after 6s — check Coolify Runtime Logs.');
                }}
              }}, 6000);
            }} catch (err) {{
              if (room) {{
                try {{ await room.disconnect(); }} catch (_) {{}}
                room = null;
              }}
              setStatus('Error: ' + err.message, 'error');
              setDiag('Check HTTPS URL, mic permission, or browser console.');
              resetUI();
              console.error(err);
            }}
          }}


                

              room.on(LivekitClient.RoomEvent.TrackSubscribed, (track) => {{
                if (track.kind === LivekitClient.Track.Kind.Audio) {{
                  const el = track.attach();
                  el.autoplay = true;
                  document.getElementById('audioContainer').appendChild(el);
                  setDiag('Agent audio connected — room: ' + data.room);
                }}
              }});

              room.on(LivekitClient.RoomEvent.ActiveSpeakersChanged, (speakers) => {{
                const agentSpeaking = speakers.some(s => s.identity !== localIdentity);
                const userSpeaking = speakers.some(s => s.identity === localIdentity);
                if (agentSpeaking) setStatus('AI is speaking...', 'speaking');
                else if (userSpeaking) setStatus('Listening to you...', 'listening');
                else setStatus(isMuted ? 'Mic muted' : 'Connected — speak now', isMuted ? '' : 'listening');
              }});

              room.on(LivekitClient.RoomEvent.Disconnected, () => {{
                setStatus('Call ended — log & cost saved to /admin', '');
                resetUI();
              }});

              await room.connect(data.url, data.token);
              localIdentity = room.localParticipant.identity;
              await room.startAudio();
              await room.localParticipant.setMicrophoneEnabled(true, {{
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true,
              }});

              callStart = Date.now();
              document.getElementById('timer').textContent = '00:00';
              timerId = setInterval(() => {{
                document.getElementById('timer').textContent = formatTime(Math.floor((Date.now() - callStart) / 1000));
              }}, 1000);

              setStatus('Connected — speak now', 'listening');
              setDiag('Mic active (echo cancel ON) | Waiting for agent in ' + data.room + '...');
              document.getElementById('startBtn').style.display = 'none';
              document.getElementById('muteBtn').style.display = 'inline-block';
              document.getElementById('stopBtn').style.display = 'inline-block';

              joinCheckId = setTimeout(() => {{
                if (room && room.remoteParticipants.size === 0) {{
                  setDiag('Warning: AI worker did not join after 6s — check Coolify Runtime Logs.');
                }}
              }}, 6000);
            }} catch (err) {{
              setStatus('Error: ' + err.message, 'error');
              setDiag('Check mic permission or browser console.');
              resetUI();
              console.error(err);
            }}
          }}

          async function toggleMute() {{
            if (!room) return;
            isMuted = !isMuted;
            await room.localParticipant.setMicrophoneEnabled(!isMuted);
            const btn = document.getElementById('muteBtn');
            btn.textContent = isMuted ? 'Unmute Mic' : 'Mute Mic';
            btn.classList.toggle('muted', isMuted);
            setStatus(isMuted ? 'Mic muted' : 'Connected — speak now', isMuted ? '' : 'listening');
          }}

          async function stopCall() {{
            if (room) {{
              await room.disconnect();
              room = null;
            }}
            resetUI();
          }}
        </script>
        {chatwoot_block}
      </body>
    </html>
    """
