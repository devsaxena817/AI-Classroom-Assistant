from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

def build_vector_db(docs):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = FAISS.from_documents(docs, embeddings)
    return vector_db