from fastapi import FastAPI
from pydantic import BaseModel

from utils.retriever import retrieve_chunks
from utils.context_formatter import format_context_with_sources
from utils.prompt import build_prompt
from utils.guardrail import medical_guardrail
from llm.ollama_llm import generate_answer

app = FastAPI(title="Diabetes RAG API")


class ChatRequest(BaseModel):
    question: str
    top_k: int = 5


@app.post("/chat")
def chat(req: ChatRequest):
    # 1️⃣ Guardrail
    guardrail_msg = medical_guardrail(req.question)

    # 2️⃣ Retrieval
    results = retrieve_chunks(req.question, top_k=req.top_k)

    contexts, sources = format_context_with_sources(results)

    # 3️⃣ Prompt
    prompt = build_prompt(req.question, contexts)

    # 4️⃣ LLM
    answer = generate_answer(prompt)

    # 5️⃣ Gắn guardrail nếu có
    if guardrail_msg:
        answer = guardrail_msg + "\n\n" + answer

    return {
        "question": req.question,
        "answer": answer,
        "sources": sources
    }
