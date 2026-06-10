from logging import Logger

from slack_bolt.context.async_context import AsyncBoltContext
from slack_bolt.context.say.async_say import AsyncSay
from slack_bolt.context.say_stream.async_say_stream import AsyncSayStream
from slack_bolt.context.set_status.async_set_status import AsyncSetStatus
from slack_sdk.models.messages.chunk import TaskUpdateChunk
from slack_sdk.web.async_client import AsyncWebClient

from agent import CaseyDeps, ToolEvent, run_casey_agent
from thread_context import session_store
from listeners.views.feedback_builder import build_feedback_blocks

# Master switch for the live tool-progress cards. True shows the task cards
# (plan checklist); False streams the answer with no task UI at all.
SHOW_TOOL_CARDS = False

# Cosmetic tools that run automatically on every message — not worth a task card.
_SKIP_TOOLS = {"add_emoji_reaction"}

# Friendly titles for known tools, shown on the live task cards.
_TOOL_TITLES = {
    "search_knowledge_base": "Searching the knowledge base",
    "check_system_status": "Checking system status",
    "create_support_ticket": "Creating a support ticket",
    "lookup_user_permissions": "Looking up your permissions",
    "trigger_password_reset": "Resetting your password",
    "mark_resolved": "Marking this resolved",
}


def _tool_title(short_name: str) -> str:
    """Map a tool's short name to a human-readable task title."""
    if short_name in _TOOL_TITLES:
        return _TOOL_TITLES[short_name]
    humanized = short_name.replace("_", " ").replace("-", " ").strip().capitalize()
    return humanized or "Working"


async def handle_message(
    client: AsyncWebClient,
    context: AsyncBoltContext,
    event: dict,
    logger: Logger,
    say: AsyncSay,
    say_stream: AsyncSayStream,
    set_status: AsyncSetStatus,
):
    """Handle messages sent to Casey via DM or in threads the bot is part of."""
    # Issue submissions are posted by the bot with metadata so the message
    # handler can run the agent on behalf of the original user.
    is_issue_submission = (
        event.get("metadata", {}).get("event_type") == "issue_submission"
    )

    # Skip message subtypes (edits, deletes, etc.) and bot messages that
    # are not issue submissions.
    if event.get("subtype"):
        return
    if event.get("bot_id") and not is_issue_submission:
        return

    is_dm = event.get("channel_type") == "im"
    is_thread_reply = event.get("thread_ts") is not None

    if is_dm:
        pass
    elif is_thread_reply:
        # Channel thread replies are handled only if the bot is already engaged
        session = session_store.get_session(context.channel_id, event["thread_ts"])
        if session is None:
            return
    else:
        # Top-level channel messages are handled by app_mentioned
        return

    streamer = None
    try:
        channel_id = context.channel_id
        text = event.get("text", "")
        thread_ts = event.get("thread_ts") or event["ts"]

        # Get session ID for conversation context
        existing_session_id = session_store.get_session(channel_id, thread_ts)

        # Add eyes reaction only to the first message (DMs only — channel
        # threads already have the reaction from the initial app_mention)
        if is_dm and not existing_session_id:
            await client.reactions_add(
                channel=channel_id,
                timestamp=event["ts"],
                name="eyes",
            )

        # Set assistant thread status with loading messages
        await set_status(
            status="Thinking...",
            loading_messages=[
                "Teaching the hamsters to type faster…",
                "Untangling the internet cables…",
                "Consulting the office goldfish…",
                "Polishing up the response just for you…",
                "Convincing the AI to stop overthinking…",
            ],
        )

        # For issue submissions the bot posted the message, so the real
        # user_id comes from the metadata rather than the event context.
        if is_issue_submission:
            user_id = event["metadata"]["event_payload"]["user_id"]
        else:
            user_id = context.user_id

        # Run the agent with deps for tool access
        deps = CaseyDeps(
            client=client,
            user_id=user_id,
            channel_id=channel_id,
            thread_ts=thread_ts,
            message_ts=event["ts"],
            user_token=context.user_token,
        )
        # Open the stream up front. With tool cards enabled, use the plan task
        # UI so tool progress renders as a live, collapsible checklist.
        if SHOW_TOOL_CARDS:
            streamer = await say_stream(task_display_mode="plan")
        else:
            streamer = await say_stream()
        task_titles: dict[str, str] = {}

        async def on_tool_event(ev: ToolEvent) -> None:
            short = ev.name.split("__")[-1]
            if ev.phase == "start":
                if short in _SKIP_TOOLS:
                    return
                title = _tool_title(short)
                task_titles[ev.id] = title
                await streamer.append(
                    chunks=[
                        TaskUpdateChunk(id=ev.id, title=title, status="in_progress")
                    ]
                )
                return

            # phase == "end": update the same card to complete/error.
            title = task_titles.get(ev.id)
            if title is None:
                return  # skipped/cosmetic tool — no card was shown
            await streamer.append(
                chunks=[
                    TaskUpdateChunk(
                        id=ev.id,
                        title=title,
                        status="error" if ev.is_error else "complete",
                        output=ev.output if ev.is_error else None,
                    )
                ]
            )

        response_text, new_session_id = await run_casey_agent(
            text,
            session_id=existing_session_id,
            deps=deps,
            on_tool_event=on_tool_event if SHOW_TOOL_CARDS else None,
        )

        # Append the final answer and finalize with feedback buttons.
        feedback_blocks = build_feedback_blocks()
        await streamer.stop(markdown_text=response_text, blocks=feedback_blocks)

        # Store session ID for future context
        if new_session_id:
            session_store.set_session(channel_id, thread_ts, new_session_id)

    except Exception as e:
        logger.exception(f"Failed to handle message: {e}")
        # If the stream was already opened, finalize it so task cards don't
        # hang in an in-progress state; otherwise post a fresh error message.
        if streamer is not None and getattr(streamer, "_state", None) != "completed":
            try:
                await streamer.stop(
                    markdown_text=f":warning: Something went wrong! ({e})"
                )
                return
            except Exception:
                logger.exception("Failed to finalize stream after error")
        await say(
            text=f":warning: Something went wrong! ({e})",
            thread_ts=event.get("thread_ts") or event.get("ts"),
        )
