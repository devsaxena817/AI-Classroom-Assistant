from langchain.chains import RetrievalQA
from src.gemini_llm import GeminiLLM

def build_rag(vector_db):
    llm = GeminiLLM(temperature=0)
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff"
    )
    return qa
