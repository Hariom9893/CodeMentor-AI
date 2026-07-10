from fastapi import APIRouter

from backend.schemas.code import CodeRequest
from backend.services.inference import analyze_code

router = APIRouter()


@router.post("/analyze")
def analyze(request: CodeRequest):

    result = analyze_code(request.code)

    return result