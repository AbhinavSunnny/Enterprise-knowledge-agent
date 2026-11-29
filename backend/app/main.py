
from fastapi import FastAPI

from backend.app.api.health import router as health_router
from backend.app.api.documents import router as documents_router
from backend.app.api.qa import router as qa_router


app = FastAPI(
    title="Enterprise Knowledge Agent",
    description=(
        "A Retrieval-Augmented Generation application "
        "for enterprise document question answering."
    ),
    version="1.0.0",
)


# Register API routers.
app.include_router(health_router)
app.include_router(documents_router)
app.include_router(qa_router)


@app.get("/")
def root():
    return {
        "application": "Enterprise Knowledge Agent",
        "status": "running",
        "documentation": "/docs",
    }
