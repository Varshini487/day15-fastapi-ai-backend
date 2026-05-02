# ============================================================
# PROJECT: FastAPI AI Chatbot Backend
# Day 15 — FastAPI, REST API, OpenAI, Pydantic
# Author: Varshini Marathi
# ============================================================

# pip install fastapi uvicorn openai langchain-openai
# Run: uvicorn main:app --reload
# Test: http://localhost:8000/docs

import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, AIMessage, SystemMessage

os.environ["OPENAI_API_KEY"] = "YOUR_API_KEY_HERE"

app = FastAPI(
    title="AI Chatbot API",
    description="A production-ready AI chatbot backend built with FastAPI + LangChain",
    version="1.0.0"
)

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

# In-memory conversation store (use a DB in production!)
conversation_histories = {}

# ── SCHEMAS ──────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default"
    system_prompt: Optional[str] = "You are a helpful AI assistant."

class ChatResponse(BaseModel):
    reply: str
    session_id: str
    message_count: int

class HistoryResponse(BaseModel):
    session_id: str
    history: List[dict]

# ── ENDPOINTS ────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "message": "AI Chatbot API is running! 🤖",
        "docs": "/docs",
        "endpoints": ["/chat", "/history/{session_id}", "/clear/{session_id}"]
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send a message and get an AI response with conversation memory."""
    session_id = request.session_id

    # Initialize session if new
    if session_id not in conversation_histories:
        conversation_histories[session_id] = [
            SystemMessage(content=request.system_prompt)
        ]

    # Add user message
    conversation_histories[session_id].append(
        HumanMessage(content=request.message)
    )

    # Get AI response
    try:
        response = llm.invoke(conversation_histories[session_id])
        reply = response.content

        # Store AI reply
        conversation_histories[session_id].append(
            AIMessage(content=reply)
        )

        return ChatResponse(
            reply=reply,
            session_id=session_id,
            message_count=len(conversation_histories[session_id]) - 1
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(session_id: str):
    """Get the full conversation history for a session."""
    if session_id not in conversation_histories:
        raise HTTPException(status_code=404, detail="Session not found")

    history = []
    for msg in conversation_histories[session_id]:
        if isinstance(msg, HumanMessage):
            history.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage):
            history.append({"role": "assistant", "content": msg.content})

    return HistoryResponse(session_id=session_id, history=history)

@app.delete("/clear/{session_id}")
async def clear_history(session_id: str):
    """Clear the conversation history for a session."""
    if session_id in conversation_histories:
        del conversation_histories[session_id]
    return {"message": f"Session {session_id} cleared successfully"}
