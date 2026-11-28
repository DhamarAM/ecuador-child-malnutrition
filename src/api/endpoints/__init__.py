from fastapi import APIRouter

from src.api.endpoints.assistant_endpoint import assistant_router

app_router = APIRouter()

app_router.include_router(assistant_router, prefix="/api")
