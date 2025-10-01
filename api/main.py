from fastapi import FastAPI, UploadFile, File
from src.loader import load_pdf
from src.embeddings import build_vector_db
from src.rag_chain import build_rag
from src.summarize import summarize_docs
from dotenv import load_dotenv
import os

load_dotenv()
os.environ["GEMINI_API_KEY"] = os.getenv("GEMINI_API_KEY")

app = FastAPI(title="AI Classroom Assistant")

# Load initial PDF
docs = load_pdf("data/syllabus.pdf")
vector_db = build_vector_db(docs)
qa = build_rag(vector_db)
summary_text = summarize_docs(docs)  # initial summary

@app.get("/")
def home():
    return {"message": "AI Classroom Assistant is running!"}

@app.get("/ask")
def ask_question(q: str):
    answer = qa.run(q)
    return {"question": q, "answer": answer}

@app.get("/summary")
def get_summary():
    """Return summary of current PDFs"""
    return {"summary": summary_text}

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload new PDF, rebuild vector DB, and summarize"""
    content = await file.read()
    with open(f"data/{file.filename}", "wb") as f:
        f.write(content)

    new_docs = load_pdf(f"data/{file.filename}")
    global vector_db, qa, summary_text
    vector_db = build_vector_db(new_docs)
    qa = build_rag(vector_db)
    summary_text = summarize_docs(new_docs)

    return {"filename": file.filename, "message": "PDF uploaded, vector DB rebuilt, and summary generated!"}