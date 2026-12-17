import asyncio
import os
import re

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    cli,
    function_tool,
)
from livekit.plugins import google

import rag

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
GEMINI_LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "").strip()
GEMINI_VOICE = os.getenv("GEMINI_VOICE", "Puck")


class ClientAssistant(Agent):
    def __init__(self, client_id: int, instructions: str):
        super().__init__(instructions=instructions)
        self.client_id = client_id

    @function_tool()
    async def search_knowledge(self, context: RunContext, query: str) -> str:
        """Search this business's knowledge base for prices, services, FAQs, or policies."""
        if not self.client_id:
            return "No client knowledge base attached."
        try:
            hits = await asyncio.to_thread(rag.search_knowledge, self.client_id, query, 4)
        except Exception as e:
            return f"Knowledge lookup error: {e}"
        if not hits:
            return "No matching information found in the knowledge base. Do not invent facts."
        return "\n---\n".join(h["content"] for h in hits)


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    await ctx.connect()

    match = re.search(r"dv-client-(\d+)-", ctx.room.name or "")
    client_id = int(match.group(1)) if match else 0
    client = await asyncio.to_thread(rag.get_client, client_id) if client_id else None

    biz_name = client["name"] if client else "DeskVoice Demo"
    bot_name = client["bot_name"] if client else "DeskVoice Assistant"
    goal = client["goal"] if client else "Help the caller and answer their questions."
    max_discount = client["max_discount"] if client else "0%"

    instructions = (
        f"You are {bot_name}, a warm, concise voice assistant calling on behalf of {biz_name}. "
        f"Speak naturally in Hinglish (mixing simple Hindi and English the way Indian customers speak), "
        f"matching the caller's language if they switch to English or Hindi. Keep replies short (1-3 sentences) "
        f"so the conversation feels like a real phone call.\n\n"
        f"Goal: {goal}\n"
        f"Discount guardrail: Never offer more than {max_discount} discount.\n"
        f"Factual grounding: Whenever the caller asks about prices, packages, services, policies, or company details, "
        f"always call the search_knowledge tool first. If the tool returns no match, say you will check with the team "
        f"and ask for their name and phone number."
    )

    model_kwargs = {
        "api_key": GEMINI_API_KEY,
        "voice": GEMINI_VOICE,
    }
    if GEMINI_LIVE_MODEL:
        model_kwargs["model"] = GEMINI_LIVE_MODEL

    session = AgentSession(llm=google.realtime.RealtimeModel(**model_kwargs))
    await session.start(
        room=ctx.room,
        agent=ClientAssistant(client_id=client_id, instructions=instructions),
    )
    await session.generate_reply(
        instructions=f"Greet the caller warmly in 1 short Hinglish sentence as {bot_name} from {biz_name} and ask how you can help."
    )


if __name__ == "__main__":
    cli.run_app(server)
