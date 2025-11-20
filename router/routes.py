from fastapi import APIRouter
from controller.AgentController import agent_router

api_router = APIRouter()

# Include route groups
api_router.include_router(agent_router, prefix="/agent", tags=["Agent RAG"])