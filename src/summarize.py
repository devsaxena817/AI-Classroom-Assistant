from langchain.chains.summarize import load_summarize_chain
from src.gemini_llm import GeminiLLM

def summarize_docs(docs):
    llm = GeminiLLM(temperature=0)
    chain = load_summarize_chain(llm, chain_type="map_reduce")
    summary = chain.run(docs)
    return summary
