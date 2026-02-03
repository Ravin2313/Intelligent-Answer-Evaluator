import warnings
import os
import sys

# Suppress all warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

from evaluator import AnswerEvaluator

app = FastAPI(title="AI Answer Quality Evaluator")

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize evaluator
evaluator = AnswerEvaluator()

class EvaluationRequest(BaseModel):
    question: str
    student_answer: str
    reference_answer: str
    max_marks: int = 10
    subject: str = "General"

class EvaluationResponse(BaseModel):
    total_score: float
    max_marks: int
    percentage: float
    breakdown: dict
    feedback: str
    ai_used: str

@app.get("/")
def read_root():
    return {"message": "AI Answer Quality Evaluator API", "status": "running"}

@app.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_answer(request: EvaluationRequest):
    try:
        result = await evaluator.evaluate(
            question=request.question,
            student_answer=request.student_answer,
            reference_answer=request.reference_answer,
            max_marks=request.max_marks,
            subject=request.subject
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "gemini_available": evaluator.gemini_available,
        "ai_model_available": evaluator.hf_available
    }

if __name__ == "__main__":
    import sys
    
    # Check if already running
    print("\n" + "="*60)
    print("🚀 Starting AI Answer Quality Evaluator")
    print("="*60 + "\n")
    
    # Use reload=False to prevent multiple initializations
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False, log_level="error")
