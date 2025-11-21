from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.inference import qa_system
import uuid
from typing import Dict

app = FastAPI(title="Retrieval Augmented QA System")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage for document text
# doc_id -> text
document_store: Dict[str, str] = {}

class AskRequest(BaseModel):
    doc_id: str
    question: str

class AskResponse(BaseModel):
    answer: str

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    try:
        contents = await file.read()
        text = qa_system.extract_text_from_pdf(contents)
        
        if not text:
            raise HTTPException(status_code=400, detail="Could not extract text from PDF")
            
        doc_id = str(uuid.uuid4())
        document_store[doc_id] = text
        
        return {"doc_id": doc_id, "filename": file.filename, "message": "File uploaded successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    if request.doc_id not in document_store:
        raise HTTPException(status_code=404, detail="Document not found")
    
    context = document_store[request.doc_id]
    
    try:
        answer = qa_system.answer_question(context=context, question=request.question)
        return AskResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Mount static files
app.mount("/", StaticFiles(directory="app/static", html=True), name="static")
