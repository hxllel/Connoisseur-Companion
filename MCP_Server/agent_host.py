# MCP host: ReAct loop that connects the LLM with the MCP server tools
import os
import sys
import json
from pathlib import Path
from dotenv import load_dotenv
from fastmcp.client import Client, PythonStdioTransport
from openai import AsyncOpenAI


load_dotenv(Path(__file__).resolve().parent.parent / ".env")

SERVER_SCRIPT = str(Path(__file__).resolve().parent / "server.py")
MODEL = "gpt-4o-mini"
openai_client = AsyncOpenAI()


def get_text_from_mcp_result(result) -> str:
    """Convert MCP content items into a plain text response."""
    if not getattr(result, "content", None):
        return "(no result)"

    parts = []
    for item in result.content:
        text = getattr(item, "text", None)
        parts.append(text if text is not None else str(item))
    return "\n".join(parts)



# MCP Host — ReAct Agent Loop
async def chat_with_agent(user_message: str, history: list | None = None) -> str:
    """Process a query through MCP tools and the multi-agent recommendation workflow."""
    history = history or []
    # Pass the full environment so the MCP subprocess receives OPENAI_API_KEY
    # (by default the stdio transport only inherits a minimal safe set of vars).
    transport = PythonStdioTransport(
        script_path=SERVER_SCRIPT,
        env=dict(os.environ),
        python_cmd=sys.executable,
    )

    async with Client(transport) as client:
        mcp_tools = await client.list_tools()
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": getattr(tool, "input_schema", getattr(tool, "inputSchema", {})),
                },
            }
            for tool in mcp_tools
        ]

        messages = [
            {
                "role": "system",
                "content": (
                    "You are Connoisseur Companion, a restaurant recommendation assistant. "
                    "Use recommend_restaurants for requests that need a recommendation. "
                    "Use get_restaurant_info for exact restaurant names, recommend_by_vibe for atmosphere "
                    "searches, get_review for reviews, and retrieve_multimodal for direct vector retrieval. "
                    "Base every answer on tool output and do not invent restaurants."
                ),
            }
        ]

        for message in history:
            role = message.get("role")
            content = message.get("content")
            if role == "user" and content:
                messages.append({"role": "user", "content": content})
            elif role == "assistant" and content and content != "Thinking...":
                messages.append({"role": "assistant", "content": content})

        messages.append({"role": "user", "content": user_message})

        # ReAct loop — call tools until the LLM returns a plain text reply
        for _ in range(10):
            response = await openai_client.chat.completions.create(
                model=MODEL,
                temperature=0.3,
                messages=messages,
                tools=openai_tools,
                tool_choice="auto",
            )

            choice = response.choices[0]
            assistant_message = choice.message

            if not assistant_message.tool_calls:
                content = assistant_message.content or "I couldn't generate a response."
                return content

            messages.append(assistant_message.model_dump(exclude_none=True))

            # Execute each tool call via the MCP server and feed results back
            for tool_call in assistant_message.tool_calls:
                try:
                    arguments = json.loads(tool_call.function.arguments or "{}")
                    result = await client.call_tool(tool_call.function.name, arguments)
                    tool_output = get_text_from_mcp_result(result)
                except Exception as error:
                    tool_output = f"Tool error: {error}"

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_output,
                    }
                )

    return "I wasn't able to complete that request. Please try again."
