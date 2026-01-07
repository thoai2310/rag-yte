from utils.retriever import retrieve_chunks
from utils.prompt import build_prompt
from llm.ollama_llm import generate_answer

question = "Lạm dụng thuốc ôn bổ thì bị sao?"

# STEP 4: retrieval
results = retrieve_chunks(question, top_k=5)

contexts = [
    {
        "text": r.payload.get("text"),
        "page": r.payload.get("page"),
        "source": r.payload.get("source"),
    }
    for r in results
]

# STEP 5: build prompt
prompt = build_prompt(question, contexts)

print("===== PROMPT =====")
print(prompt)

# STEP 5: LLM generate
answer = generate_answer(prompt)

print("\n===== ANSWER =====")
print(answer)
