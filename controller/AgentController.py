from fastapi import APIRouter, HTTPException, Request

from service.AgentService import AgentService

agent_router = APIRouter()

@agent_router.post("/query")
async def agent_query(request: Request):
    """
    Process a query with agent Rag.

    - **Request body:** JSON with query
    - **Returns:** String - response query
    """
    try:
        data = await request.json()
        result = AgentService.query_agent(data)
        return result
    except ValueError as e:
        # Handle known validation or business logic errors
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        # Handle unexpected errors
        raise HTTPException(status_code=500, detail="Internal server error")