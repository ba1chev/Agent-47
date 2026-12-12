from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.srv.routes.routes_chat import router as router_chat

STATIC = Path(__file__).parent / "static"

app = FastAPI(title = "Agent-47")
app.include_router(router_chat)
app.mount("/static", StaticFiles(directory = STATIC), name = "static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
