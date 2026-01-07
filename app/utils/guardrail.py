FORBIDDEN_KEYWORDS = [
    "chẩn đoán",
    "điều trị",
    "uống thuốc",
    "liều lượng",
    "thay thế bác sĩ"
]


def medical_guardrail(question: str):
    for kw in FORBIDDEN_KEYWORDS:
        if kw in question.lower():
            return (
                "Tôi không thể đưa ra chẩn đoán hay hướng dẫn điều trị. "
                "Thông tin sau đây chỉ mang tính tham khảo y tế."
            )
    return None
