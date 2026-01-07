from utils.retriever import retrieve_chunks

question = "Đái tháo đƣờng typ 2 là gì?"

results = retrieve_chunks(question, top_k=5)

print(f"❓ Câu hỏi: {question}\n")

for i, r in enumerate(results, start=1):
    print(f"--- KẾT QUẢ {i} ---")
    print("Score:", r.score)
    print("Text:", r.payload.get("text")[:500])
    print("Metadata:", {k: v for k, v in r.payload.items() if k != "text"})
    print()
