# Libraries to create our MCP host application
import os
import json
import gradio as gr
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


# Configuration
project_id = (
    os.environ.get("WATSONX_AI_PROJECT_ID")
    or os.environ.get("WATSONX_PROJECT_ID")
)

# MCP Host — ReAct Agent Loop
async def chat_with_agent(user_message: str, history: list | None = None) -> str:
    """Process a query through MCP tools and the multi-agent recommendation workflow."""
    history = history or []
    transport = PythonStdioTransport(script_path=SERVER_SCRIPT)

    async with Client(transport) as client:
        mcp_tools = await client.list_tools()
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.inputSchema,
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


# Gradio Event Handler
async def handle_chat(user_message, history):
    if not user_message or not user_message.strip():
        yield history or []
        return

    history = history or []
    history = history + [
        {"role": "user", "content": user_message.strip()},
        {"role": "assistant", "content": "Thinking..."},
    ]
    yield history

    response_text = await chat_with_agent(user_message.strip(), history[:-2])
    history[-1] = {"role": "assistant", "content": response_text}
    yield history


# Gradio Interface
with gr.Blocks(title="Connoisseur Companion") as demo:
    gr.Markdown(
        "# Connoisseur Companion\n"
        "Your AI guide to California's restaurant scene. Ask for a recommendation "
        "by cuisine, ambience, location, or dish."
    )

    chatbot = gr.Chatbot(height=500)
    msg_input = gr.Textbox(
        label="Ask about restaurants",
        placeholder='e.g., "Find a romantic restaurant with ocean views"',
    )

    with gr.Row():
        btn1 = gr.Button("Find moody restaurants", size="sm")
        btn2 = gr.Button("Tell me about the Gilded Artichoke", size="sm")
        btn3 = gr.Button("Zen dining in Little Tokyo", size="sm")

    msg_input.submit(handle_chat, [msg_input, chatbot], [chatbot])
    msg_input.submit(lambda: "", None, msg_input)

    btn1.click(
        handle_chat,
        [gr.State("Find me some moody restaurants"), chatbot],
        [chatbot],
    )
    btn2.click(
        handle_chat,
        [gr.State("Tell me about The Gilded Artichoke"), chatbot],
        [chatbot],
    )
    btn3.click(
        handle_chat,
        [gr.State("Find a zen dining experience in Little Tokyo"), chatbot],
        [chatbot],
    )


# Launch the App
if __name__ == "__main__":
    print("Starting Connoisseur Companion...")
    demo.launch(share=True, theme=gr.themes.Soft())




