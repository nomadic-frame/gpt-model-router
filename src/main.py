"""FastAPI application entry point for GPT Model Router."""

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

from src.config import Settings, get_settings
from src.utils.logging import setup_logging
from src.models.requests import ChatCompletionRequest
from src.models.responses import ChatCompletionResponse

setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    logger.info("Starting GPT Model Router...")
    # Initialize database, load models, etc.
    yield
    logger.info("Shutting down GPT Model Router...")


app = FastAPI(
    title="GPT Model Router",
    description="Intelligent AI model routing with cost optimization",
    version="0.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "version": "0.1.0"}


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "GPT Model Router",
        "version": "0.1.0",
        "docs": "/docs"
    }


@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    settings: Settings = Depends(get_settings)
):
    """
    OpenAI-compatible chat completions endpoint.
    Routes to optimal provider based on task classification.
    """
    # TODO: Implement routing logic in Phase 2
    return JSONResponse(
        content={
            "id": "router-placeholder",
            "object": "chat.completion",
            "created": 1700000000,
            "model": request.model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Router placeholder response. Full implementation in Phase 2."
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            }
        },
        headers={
            "X-Router-Provider": "placeholder",
            "X-Router-Model": request.model,
            "X-Router-Confidence": "0.0",
            "X-Router-Cost": "0.0"
        }
    )


@app.get("/v1/models")
async def list_models():
    """List available models."""
    return {
        "object": "list",
        "data": [
            {"id": "router-auto", "object": "model", "owned_by": "router"},
            {"id": "gpt-5.4-standard", "object": "model", "owned_by": "openai"},
            {"id": "gpt-5.4-thinking", "object": "model", "owned_by": "openai"},
            {"id": "deepseek-v4", "object": "model", "owned_by": "deepseek"},
            {"id": "claude-sonnet", "object": "model", "owned_by": "anthropic"},
        ]
    }
