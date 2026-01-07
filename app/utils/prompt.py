def build_prompt(question: str, contexts: list[str]) -> str:
    context_text = "\n\n".join(f"- {c}" for c in contexts)

    prompt = f"""
Bạn là trợ lý y tế.
Chỉ sử dụng thông tin trong TÀI LIỆU dưới đây.
Không suy đoán, không dùng kiến thức bên ngoài.
Không tạo nguồn trích dẫn.

=====================
TÀI LIỆU:
{context_text}
=====================

CÂU HỎI:
{question}

TRẢ LỜI:
"""
    return prompt.strip()
