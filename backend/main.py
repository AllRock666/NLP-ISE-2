from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from nlp_engine import get_nlp_engine

app = FastAPI(title="NLP Backend API")

# Configure CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # For dev, allow all
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TextRequest(BaseModel):
    text: str

class QARequest(BaseModel):
    context: str
    question: str

@app.get("/api/health")
def health_check():
    return {"status": "healthy"}

@app.post("/api/sentiment")
def analyze_sentiment(req: TextRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    try:
        engine = get_nlp_engine()
        result = engine.analyze_sentiment(req.text)
        return {"status": "success", "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/summarize")
def summarize_text(req: TextRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    try:
        engine = get_nlp_engine()
        result = engine.summarize_text(req.text)
        return {"status": "success", "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ner")
def extract_entities(req: TextRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    try:
        engine = get_nlp_engine()
        result = engine.extract_entities(req.text)
        return {"status": "success", "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/qa")
def answer_question(req: QARequest):
    if not req.context.strip() or not req.question.strip():
        raise HTTPException(status_code=400, detail="Context and Question cannot be empty.")
    try:
        engine = get_nlp_engine()
        result = engine.answer_question(req.context, req.question)
        return {"status": "success", "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
