"""FastAPI application wiring: CORS, a health check, and the chat router."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.chat import router as chat_router

app = FastAPI(title="chatbot-ia", version="0.1.0")

 # Lets the browser frontend (M1, on :4200) call this API from another origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "http://127.0.0.1:4200"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}