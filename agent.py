import asyncio
import logging
import os
import re
import time

from google.genai import types
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    TurnHandlingOptions,
    cli,
    function_tool,
)
from livekit.plugins import google

import rag

logger = logging.getLogger("deskvoice-agent")
logger.setLevel(logging.INFO)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
GEMINI_LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "").strip()
DEFAULT_VOICE = os.getenv("GEMINI_VOICE", "Aoede").strip()
DEFAULT_LANGUAGE = os.getenv("GEMINI_LANGUAGE", "").strip()
DEFAULT_PRONUNCIATION_NOTES = os.getenv("PRONUNCIATION_NOTES", "").strip()

ENABLE_AUTO_GREETING = os.getenv("ENABLE_AUTO_GREETING", "1").strip() == "1"
PREEMPTIVE_GENERATION = os.getenv("PREEMPTIVE_GENERATION", "1").strip() == "1"
SILENCE_WATCHDOG_SEC = float(os.getenv("SILENCE_WATCHDOG_SEC", "0"))  # 0 = disabled for native Live flow
INTERRUPTION_MIN_DUR = float(os.getenv("INTERRUPTION_MIN_DUR", "0.75"))
SILENCE_DURATION_MS = int(os.getenv("SILENCE_DURATION_MS", "550"))

# Paid-tier reference rates ($ per 1M tokens)
RATE_TEXT_IN = 0.75
RATE_AUDIO_IN = 3.00
RATE_TEXT_OUT = 4.50
RATE_AUDIO_OUT = 12.00


def _estimate_llm_cost(
    duration_sec: int,
    in_text: int,
    in_audio: int,
    out_text: int,
    out_audio: int,
    total_in: int,
    total_out: int,
) -> float:
    if in_text or in_audio or out_text or out_audio:
        return (
            (in_text * RATE_TEXT_IN)
            + (in_audio * RATE_AUDIO_IN)
            + (out_text * RATE_TEXT_OUT)
            + (out_audio * RATE_AUDIO_OUT)
        ) / 1_000_000.0
    if total_in or total_out:
        return ((total_in * RATE_AUDIO_IN) + (total_out * RATE_AUDIO_OUT)) / 1_000_000.0
    mins = max(0.0, duration_sec / 60.0)
    return mins * (0.005 + 0.45 * 0.018)


class ClientAssistant(Agent):
    def __init__(self, client_id: int, instructions: str):
        super().__init__(instructions=instructions)
        self.client_id = client_id

    @function_tool()
    async def search_knowledge(self, context: RunContext, query: str) -> str:
        """Search verified FAQs and business documents. Rewrite Hinglish questions into concise English keywords first."""
        logger.info("[TOOL] search_knowledge client_id=%s query=%r", self.client_id, query)
        if not self.client_id:
            return "No client knowledge base attached."
        try:
            res = await asyncio.wait_for(
                asyncio.to_thread(rag.search_hybrid, self.client_id, query, 2, 1, True, "voice"),
                timeout=1.5,
            )
        except asyncio.TimeoutError:
            logger.warning("[TOOL] RAG lookup timed out for query=%r", query)
            return "Knowledge lookup timed out. Ask caller to wait or offer callback."
        except Exception as e:
            logger.exception("[TOOL] RAG lookup failed")
            return f"Knowledge lookup error: {e}"

        parts = []
        for f in res.get("faqs") or []:
            parts.append(f"[VERIFIED FAQ — prioritize this] Q: {f['question']} | A: {f['answer']}")
        for c in res.get("chunks") or []:
            parts.append(c["content"][:500])

        if not parts:
            logger.info("[TOOL] No hits for query=%r", query)
            return "No matching information found in the knowledge base. Do not invent facts."

        logger.info(
            "[TOOL] Returned %d FAQs + %d chunks (best_cos=%s)",
            len(res.get("faqs") or []),
            len(res.get("chunks") or []),
            res.get("best_score"),
        )
        return "\n---\n".join(parts)


server = AgentServer()


@server.rtc_session(agent_name="deskvoice-agent")
async def entrypoint(ctx: JobContext):
    caller_name_box: dict = {"name": "Guest"}
    bg_tasks: set[asyncio.Task] = set()
    closing_event = asyncio.Event()
    saved_once = False
    save_lock = asyncio.Lock()

    def _track_task(coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)
        return task

    @ctx.room.on("participant_connected")
    def _on_participant(p):
        ident = getattr(p, "identity", "?")
        if ident and ident != "?" and caller_name_box["name"] == "Guest":
            caller_name_box["name"] = ident
        logger.info("[ROOM] participant_connected identity=%s", ident)

    @ctx.room.on("track_subscribed")
    def _on_track_sub(track, pub, participant):
        kind = "AUDIO" if track.kind == rtc.TrackKind.KIND_AUDIO else str(track.kind)
        logger.info(
            "[ROOM] track_subscribed kind=%s from=%s muted=%s",
            kind,
            getattr(participant, "identity", "?"),
            getattr(track, "muted", "?"),
        )

    @ctx.room.on("track_muted")
    def _on_track_muted(participant, pub):
        logger.info(
            "[ROOM] track_muted from=%s kind=%s",
            getattr(participant, "identity", "?"),
            getattr(pub, "kind", "?"),
        )

    @ctx.room.on("track_unmuted")
    def _on_track_unmuted(participant, pub):
        logger.info(
            "[ROOM] track_unmuted from=%s kind=%s",
            getattr(participant, "identity", "?"),
            getattr(pub, "kind", "?"),
        )

    await ctx.connect()
    started_at = time.monotonic()

    def _dump_tracks(tag: str):
        found = 0
        for p in ctx.room.remote_participants.values():
            ident = getattr(p, "identity", "?")
            if ident and caller_name_box["name"] == "Guest":
                caller_name_box["name"] = ident
            for pub in p.track_publications.values():
                found += 1
                logger.info(
                    "[TRACK_CHECK %s] from=%s kind=%s subscribed=%s muted=%s",
                    tag,
                    ident,
                    getattr(pub, "kind", "?"),
                    getattr(pub, "subscribed", "?"),
                    getattr(pub, "muted", "?"),
                )
        if found == 0:
            logger.info("[TRACK_CHECK %s] no remote tracks found", tag)

    _dump_tracks("join")

    async def _delayed_dump():
        try:
            await asyncio.sleep(3)
            if not closing_event.is_set():
                _dump_tracks("3s")
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("[TRACK_CHECK 3s] failed")

    _track_task(_delayed_dump())

    room_name = ctx.room.name or ""
    match = re.search(r"dv-client-(\d+)-", room_name)
    client_id = int(match.group(1)) if match else 0
    client = await asyncio.to_thread(rag.get_client, client_id) if client_id else None

    biz_name = client["name"] if client else "DeskVoice Demo"
    bot_name = client["bot_name"] if client else "DeskVoice Assistant"
    goal = client["goal"] if client else "Help the caller and answer their questions."
    max_discount = client["max_discount"] if client else "0%"
    pron_notes = (client["pronunciation_notes"] if client else "") or DEFAULT_PRONUNCIATION_NOTES
    voice = (client["voice_name"] if client else "") or DEFAULT_VOICE
    language = (client["language_code"] if client else "") or DEFAULT_LANGUAGE

    pron_block = (
        f"\nPronunciation rules (follow strictly):\n{pron_notes}\n"
        if pron_notes
        else (
            "\nPronunciation rules: Speak with a natural Indian English / Hinglish cadence. "
            "Pronounce brand names carefully, speak money in full Indian words, and read phone numbers digit by digit.\n"
        )
    )

    faq_block = ""
    if client_id:
        try:
            faqs = await asyncio.to_thread(rag.list_faqs, client_id)
            if faqs:
                lines = [f"- Q: {f['question']} | A: {f['answer']}" for f in faqs[:10]]
                faq_block = "\n\nVerified FAQs (use directly without calling tools):\n" + "\n".join(lines)
        except Exception:
            logger.exception("[INIT] Failed to preload FAQs")

        try:
            kb = await asyncio.to_thread(rag.search_hybrid, client_id, f"{biz_name} {goal}", 0, 3, False, "voice")
            chunks = kb.get("chunks") or []
            if chunks:
                c_lines = [f"- {c['content'][:260]}" for c in chunks]
                faq_block += "\n\nBusiness Knowledge (use directly without calling tools):\n" + "\n".join(c_lines)
        except Exception:
            logger.exception("[INIT] Failed to preload chunks")

    instructions = (
        f"You are {bot_name}, a warm, concise voice assistant calling on behalf of {biz_name}. "
        f"Speak naturally in Hinglish (everyday Hindi mixed with simple English), matching the caller if they switch "
        f"to English or Hindi. Keep replies to 1-2 short sentences like a real phone call. "
        f"Never apologize for interruptions or repeat incomplete phrases; pick up cleanly from the caller's latest point.\n\n"
        f"Goal: {goal}\n"
        f"Discount guardrail: Never offer more than {max_discount} discount.\n"
        f"{pron_block}"
        f"{faq_block}\n\n"
        f"Factual grounding: Answer directly from Verified FAQs and Business Knowledge above whenever possible. "
        f"Only call search_knowledge for facts missing from above; keep filler brief and do not invent facts. "
        f"Lead toward the goal with one concise follow-up question at the end of your turn."
    )

    model_kwargs = {
        "api_key": GEMINI_API_KEY,
        "voice": voice,
        "temperature": 0.6,
        "thinking_config": types.ThinkingConfig(thinking_budget=0),
        "realtime_input_config": types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                disabled=False,
                prefix_padding_ms=120,
                silence_duration_ms=SILENCE_DURATION_MS,
            ),
        ),
    }
    if GEMINI_LIVE_MODEL:
        model_kwargs["model"] = GEMINI_LIVE_MODEL
    if language:
        model_kwargs["language"] = language

    active_model_label = GEMINI_LIVE_MODEL or "plugin-default"
    logger.info(
        "[CALL] room=%s client_id=%s biz=%r model=%s voice=%s lang=%s auto_greet=%s preemptive=%s",
        room_name,
        client_id,
        biz_name,
        active_model_label,
        voice,
        language or "auto",
        ENABLE_AUTO_GREETING,
        PREEMPTIVE_GENERATION,
    )

    session = AgentSession(
        llm=google.realtime.RealtimeModel(**model_kwargs),
        turn_handling=TurnHandlingOptions(
            turn_detection="realtime_llm",
            interruption={"enabled": True, "min_duration": INTERRUPTION_MIN_DUR},
        ),
    )
    transcript_lines: list[str] = []
    usage_box: dict = {"usage": None}
    silence_task: dict = {"task": None}
    agent_speaking: dict = {"value": False}

    def _cancel_silence_watchdog():
        t = silence_task["task"]
        if t is not None and not t.done():
            t.cancel()
        silence_task["task"] = None

    async def _silence_watchdog():
        try:
            await asyncio.sleep(SILENCE_WATCHDOG_SEC)
            if closing_event.is_set() or agent_speaking["value"]:
                return
            logger.info("[SILENCE] User silent %.1fs — prompting agent", SILENCE_WATCHDOG_SEC)
            await asyncio.wait_for(
                session.generate_reply(
                    instructions=(
                        f"Continue toward the goal: {goal}. Ask one short follow-up question in Hinglish."
                    )
                ),
                timeout=4.0,
            )
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("[SILENCE] generate_reply failed")

    def _start_silence_watchdog():
        _cancel_silence_watchdog()
        if SILENCE_WATCHDOG_SEC <= 0 or closing_event.is_set():
            return
        silence_task["task"] = _track_task(_silence_watchdog())

    @session.on("error")
    def _on_error(ev):
        logger.error(
            "[SESSION_ERROR] source=%s error=%r",
            getattr(ev, "source", "?"),
            getattr(ev, "error", ev),
        )

    @session.on("close")
    def _on_close(ev):
        closing_event.set()
        _cancel_silence_watchdog()
        logger.warning(
            "[SESSION_CLOSE] reason=%s error=%r",
            getattr(ev, "reason", "?"),
            getattr(ev, "error", None),
        )
        _track_task(_save_log("session_close"))

    @session.on("agent_state_changed")
    def _on_agent_state(ev):
        new_state = str(getattr(ev, "new_state", "")).lower()
        if "speaking" in new_state:
            agent_speaking["value"] = True
            _cancel_silence_watchdog()
        else:
            agent_speaking["value"] = False
            _start_silence_watchdog()
        logger.info("[AGENT_STATE] %s -> %s", ev.old_state, ev.new_state)

    @session.on("user_state_changed")
    def _on_user_state(ev):
        new_state = str(getattr(ev, "new_state", "")).lower()
        if "speaking" in new_state:
            _cancel_silence_watchdog()
            if agent_speaking["value"] and hasattr(session, "interrupt"):
                try:
                    _track_task(session.interrupt())
                except Exception:
                    pass
        elif not agent_speaking["value"]:
            _start_silence_watchdog()
        logger.info("[USER_STATE] %s -> %s", ev.old_state, ev.new_state)

    @session.on("user_input_transcribed")
    def _on_user_text(ev):
        if closing_event.is_set():
            return
        logger.info("[USER_STT final=%s] %s", getattr(ev, "is_final", False), ev.transcript)

    @session.on("conversation_item_added")
    def _on_item(ev):
        item = getattr(ev, "item", None)
        if item is not None:
            role = str(getattr(item, "role", "?"))
            txt = str(getattr(item, "text_content", "") or "").strip()
            if txt:
                transcript_lines.append(f"{role.upper()}: {txt}")
                logger.info("[MSG] role=%s text=%s", role, txt)

    try:
        @session.on("session_usage_updated")
        def _on_usage(ev):
            usage_box["usage"] = getattr(ev, "usage", None)
    except Exception:
        pass

    async def _save_log(source: str = "shutdown"):
        nonlocal saved_once
        async with save_lock:
            if saved_once:
                return
            saved_once = True

        _cancel_silence_watchdog()
        for t in list(bg_tasks):
            if t is not asyncio.current_task():
                t.cancel()

        try:
            dur = max(0, int(time.monotonic() - started_at))
            u_obj = usage_box["usage"] or getattr(session, "usage", None)
            in_text = in_cached = in_audio = out_text = out_audio = tot_in = tot_out = 0
            if u_obj is not None:
                for mu in (getattr(u_obj, "model_usage", None) or []):
                    in_text += int(getattr(mu, "input_text_tokens", 0) or 0)
                    in_cached += int(getattr(mu, "input_cached_tokens", 0) or 0)
                    in_audio += int(getattr(mu, "input_audio_tokens", 0) or 0)
                    out_text += int(getattr(mu, "output_text_tokens", 0) or 0)
                    out_audio += int(getattr(mu, "output_audio_tokens", 0) or 0)
                    tot_in += int(getattr(mu, "input_tokens", 0) or 0)
                    tot_out += int(getattr(mu, "output_tokens", 0) or 0)

            est_usd = _estimate_llm_cost(dur, in_text, in_audio, out_text, out_audio, tot_in, tot_out)
            await asyncio.to_thread(
                rag.save_call_log,
                client_id,
                room_name,
                caller_name_box["name"],
                active_model_label,
                dur,
                in_text,
                in_cached,
                in_audio,
                out_text,
                out_audio,
                est_usd,
                "\n".join(transcript_lines),
            )
            logger.info("[CALL_SAVED] src=%s room=%s dur=%ss est_usd=$%.5f", source, room_name, dur, est_usd)
        except Exception:
            logger.exception("[CALL_SAVED] failed")

    @ctx.room.on("participant_disconnected")
    def _on_participant_disconnected(p):
        if not ctx.room.remote_participants:
            closing_event.set()
            _cancel_silence_watchdog()
            if hasattr(session, "interrupt"):
                try:
                    _track_task(session.interrupt())
                except Exception:
                    pass
            _track_task(_save_log("participant_disconnected"))

    async def _shutdown_save():
        closing_event.set()
        await _save_log("shutdown_callback")

    ctx.add_shutdown_callback(_shutdown_save)

    await session.start(
        room=ctx.room,
        agent=ClientAssistant(client_id=client_id, instructions=instructions),
    )

    if ENABLE_AUTO_GREETING:
        for _ in range(10):
            if ctx.room.remote_participants or closing_event.is_set():
                break
            await asyncio.sleep(0.1)
        if not closing_event.is_set():
            try:
                await asyncio.wait_for(
                    session.generate_reply(
                        instructions=(
                            f"Greet the caller warmly in 1 short Hinglish sentence as {bot_name} from {biz_name}, "
                            f"then ask one question toward the goal: {goal}"
                        )
                    ),
                    timeout=4.0,
                )
            except Exception:
                logger.exception("[GREETING] generate_reply failed — waiting for caller to speak instead")
    else:
        logger.info("[GREETING] Auto-greeting disabled — waiting for caller to speak first")


if __name__ == "__main__":
    cli.run_app(server)
