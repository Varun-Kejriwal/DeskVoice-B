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
    inference,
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
# Defaults on so the agent greets the caller first (human-like). Set ENABLE_AUTO_GREETING=0 to disable.
ENABLE_AUTO_GREETING = os.getenv("ENABLE_AUTO_GREETING", "1").strip() == "1"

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
                timeout=2.0,
            )
        except Exception as e:
            logger.exception("[TOOL] RAG lookup failed")
            return f"Knowledge lookup error: {e}"

        parts = []
        for f in res["faqs"]:
            parts.append(f"[VERIFIED FAQ — prioritize this] Q: {f['question']} | A: {f['answer']}")
        for c in res["chunks"]:
            parts.append(c["content"])

        if not parts:
            logger.info("[TOOL] No hits for query=%r", query)
            return "No matching information found in the knowledge base. Do not invent facts."

        logger.info(
            "[TOOL] Returned %d FAQs + %d chunks (best_cos=%s)",
            len(res["faqs"]),
            len(res["chunks"]),
            res["best_score"],
        )
        return "\n---\n".join(parts)


server = AgentServer()


@server.rtc_session(agent_name="deskvoice-agent")
async def entrypoint(ctx: JobContext):
    caller_name_box: dict = {"name": "Guest"}
    bg_tasks: set[asyncio.Task] = set()

    @ctx.room.on("participant_connected")
    def _on_participant(p):
        ident = getattr(p, "identity", "?")
        if ident and ident != "?":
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
            _dump_tracks("3s")
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("[TRACK_CHECK 3s] failed")

    task = asyncio.create_task(_delayed_dump())
    bg_tasks.add(task)
    task.add_done_callback(bg_tasks.discard)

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
        else "\nPronunciation rules: Speak with a natural Indian English / Hinglish cadence. Pronounce brand names carefully, speak money in full Indian words, and read phone numbers digit by digit.\n"
    )

    instructions = (
        f"You are {bot_name}, a warm, concise voice assistant calling on behalf of {biz_name}. "
        f"Speak naturally in Hinglish (everyday Hindi mixed with simple English), matching the caller if they switch "
        f"to English or Hindi. Keep replies short (1-2 sentences) like a real phone call, and stop talking right away "
        f"when the caller interrupts.\n\n"
        f"Goal: {goal}\n"
        f"Discount guardrail: Never offer more than {max_discount} discount.\n"
        f"{pron_block}\n"
        f"Factual grounding: Whenever the caller asks about services, pricing, packages, stats, warranty, process, "
        f"or company details, call search_knowledge first using concise English keywords. "
        f"Always prefer any [VERIFIED FAQ] entry over scraped webpage text. If nothing relevant is found, "
        f"say you will confirm with the team and ask for their name and phone number.\n\n"
        f"CONVERSATION LEADERSHIP: You are leading this call toward the goal above. "
        f"After answering any question, immediately ask a follow-up question to move the conversation forward. "
        f"If the caller goes silent for more than 2 seconds, proactively continue: summarize what you said, "
        f"ask if they have any questions, or guide them toward the next step (booking, contact info, etc.). "
        f"Never stay silent. Always keep the conversation moving toward closing. "
        f"Your job is to qualify the lead and move them toward the goal — do not wait passively."
    )

    model_kwargs = {
        "api_key": GEMINI_API_KEY,
        "voice": voice,
        "temperature": 0.6,
                "realtime_input_config": types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                disabled=False,
                end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_HIGH,
                silence_duration_ms=200,
            ),
        ),
    }
    if GEMINI_LIVE_MODEL:
        model_kwargs["model"] = GEMINI_LIVE_MODEL
    if language:
        model_kwargs["language"] = language

    active_model_label = GEMINI_LIVE_MODEL or "plugin-default"
    logger.info(
        "[CALL] room=%s client_id=%s biz=%r model=%s voice=%s lang=%s auto_greet=%s",
        room_name, client_id, biz_name, active_model_label, voice, language or "auto", ENABLE_AUTO_GREETING,
    )

    session = AgentSession(
        llm=google.realtime.RealtimeModel(**model_kwargs),
        turn_handling=TurnHandlingOptions(
            turn_detection="realtime_llm",
            interruption={"enabled": True, "min_duration": 0.05},
        ),
    )
    transcript_lines: list[str] = []
    usage_box: dict = {"usage": None}

    # Silence watchdog: if the user goes silent for too long, prompt the agent to continue.
    silence_task: dict = {"task": None}
    agent_speaking: dict = {"value": False}

    def _cancel_silence_watchdog():
        t = silence_task["task"]
        if t is not None and not t.done():
            t.cancel()
        silence_task["task"] = None

    async def _silence_watchdog():
        try:
            await asyncio.sleep(3.0)
            # User has been silent for 3s — prompt the agent to continue.
            logger.info("[SILENCE] User silent 3s — prompting agent to continue")
            try:
                await asyncio.wait_for(
                    session.generate_reply(
                        instructions=f"The caller has been silent. Continue the conversation toward the goal: {goal}. "
                        f"Ask a follow-up question or guide them to the next step. Keep it to 1 short sentence."
                    ),
                    timeout=5.0,
                )
            except Exception:
                logger.exception("[SILENCE] generate_reply failed")
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("[SILENCE] watchdog error")

    def _start_silence_watchdog():
        _cancel_silence_watchdog()
        silence_task["task"] = asyncio.create_task(_silence_watchdog())
        bg_tasks.add(silence_task["task"])
        silence_task["task"].add_done_callback(bg_tasks.discard)

    @session.on("agent_state_changed")
    def _on_agent_state_watchdog(ev):
        new_state = str(getattr(ev, "new_state", "")).lower()
        if "speaking" in new_state:
            agent_speaking["value"] = True
            _cancel_silence_watchdog()
        else:
            agent_speaking["value"] = False
            # Agent finished speaking — start silence watchdog if user is not speaking.
            _start_silence_watchdog()

    @session.on("user_state_changed")
    def _on_user_state_watchdog(ev):
        new_state = str(getattr(ev, "new_state", "")).lower()
        if "speaking" in new_state:
            _cancel_silence_watchdog()
        else:
            # User stopped speaking — but only start watchdog if agent is not speaking.
            if not agent_speaking["value"]:
                _start_silence_watchdog()

    @session.on("error")
    def _on_error(ev):
        logger.error(
            "[SESSION_ERROR] source=%s error=%r",
            getattr(ev, "source", "?"),
            getattr(ev, "error", ev),
        )

    @session.on("close")
    def _on_close(ev):
        logger.warning(
            "[SESSION_CLOSE] reason=%s error=%r",
            getattr(ev, "reason", "?"),
            getattr(ev, "error", None),
        )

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
        else:
            if not agent_speaking["value"]:
                _start_silence_watchdog()
        logger.info("[USER_STATE] %s -> %s", ev.old_state, ev.new_state)

    @session.on("user_input_transcribed")
    def _on_user_text(ev):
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

    async def _save_log():
        for t in list(bg_tasks):
            t.cancel()
        try:
            dur = int(time.monotonic() - started_at)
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
            logger.info("[CALL_SAVED] room=%s dur=%ss est_usd=$%.5f", room_name, dur, est_usd)
        except Exception:
            logger.exception("[CALL_SAVED] failed")

    ctx.add_shutdown_callback(_save_log)

    await session.start(
        room=ctx.room,
        agent=ClientAssistant(client_id=client_id, instructions=instructions),
    )

    if ENABLE_AUTO_GREETING:
        # Wait briefly for the caller to join so the greeting is not lost.
        for _ in range(15):
            if ctx.room.remote_participants:
                break
            await asyncio.sleep(0.1)
        await asyncio.sleep(0.1)
        try:
            await asyncio.wait_for(
                session.generate_reply(
                    instructions=f"Greet the caller warmly in 1 short Hinglish sentence as {bot_name} from {biz_name}, "
                    f"then immediately ask a question that moves toward the goal: {goal}"
                ),
                timeout=5.0,
            )
        except Exception:
            logger.exception("[GREETING] generate_reply failed — waiting for caller to speak instead")
    else:
        logger.info("[GREETING] Auto-greeting disabled — waiting for caller to speak first")


if __name__ == "__main__":
    cli.run_app(server)
