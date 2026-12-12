"""FastAPI application wiring: CORS, a health check, and the chat router."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app.api.chat import router as chat_router
from app.api.locate import router as locate_router

app = FastAPI(title="chatbot-ia", version="0.1.0")

 # Lets the browser frontend (M1, on :4200) call this API from another origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "http://127.0.0.1:4200"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)
app.include_router(locate_router)
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
 # Serve the 3D-globe frontend (CesiumJS) as static files under /ui.
  # A mount at "/" would be greedy and shadow the API routes, so we scope it.
app.mount("/ui", StaticFiles(directory="web", html=True), name="ui")