from fastapi import APIRouter, Response
from app.services import ai_service
from app.schemas.analysis import AnalysisRequest, AnalysisResponse

router = APIRouter()

@router.post("/analyze", response_model=AnalysisResponse)
async def analyze(request: AnalysisRequest, response: Response):
    result = await ai_service.analyze(request)
    for header_name, header_value in ai_service.get_response_headers(result).items():
        response.headers[header_name] = header_value
    return result.data
