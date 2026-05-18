from fastapi import APIRouter, Response
from app.schemas.chat import ChatRequest, ChatResponse
from app.services import ai_service

router = APIRouter()

@router.post("/diagnose", response_model=ChatResponse)
async def diagnose(request: ChatRequest, response: Response) -> ChatResponse:
    """
    Endpoint that receives a ChatRequest and returns the AI's response.

    Args:
        request (ChatRequest): The request containing the message, optional image URL, message history, and context flag.

    Returns:
        ChatResponse: The AI's response containing the diagnosis or information requested.
    """
    result = await ai_service.ask_ai(request)
    for header_name, header_value in ai_service.get_response_headers(result).items():
        response.headers[header_name] = header_value
    return result.data
