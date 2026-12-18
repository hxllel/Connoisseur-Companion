# HTTP API that exposes the MCP host to the React frontend
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import os

from agent_host import chat_with_agent

app = FastAPI(title="Connoisseur Companion API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[Message] = []


class ChatResponse(BaseModel):
    reply: str


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Empty message")
    try:
        reply = await chat_with_agent(message, [m.model_dump() for m in request.history])
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Agent error: {error}") from error
    return ChatResponse(reply=reply)
