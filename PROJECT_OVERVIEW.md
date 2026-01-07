# RAG Diabetes Chatbot - Tổng Quan Dự Án

## 📋 Mô Tả Dự Án

Dự án xây dựng chatbot RAG (Retrieval-Augmented Generation) để tra cứu tài liệu y tế về bệnh tiểu đường. Hệ thống sử dụng vector database (Qdrant) để lưu trữ và tìm kiếm tài liệu, kết hợp với LLM (Ollama) để tạo câu trả lời dựa trên ngữ cảnh.

---

## 🏗️ Kiến Trúc Hệ Thống

```
User Question → Guardrail → Retrieval → Prompt Building → LLM → Answer
                     ↓            ↓            ↓           ↓
                  Filter    Vector Search   Context    Generate
```

---

## 🔄 Luồng Chương Trình Chi Tiết (End-to-End Flow)

Phần này giải thích chi tiết luồng chương trình từ khi user gửi câu hỏi đến khi nhận được response, với ví dụ cụ thể.

### **Ví Dụ: Câu Hỏi "Bài thuốc trong tài liệu đề cập đến là gì?"**

---

### **Bước 0: Khởi Động (Startup)**

**Khi nào:** Khi container `rag_api` khởi động

**Chương trình chạy:**
```python
# app/api.py
app = FastAPI(title="Diabetes RAG API")  # Khởi tạo FastAPI server
```

**Kết quả:**
- FastAPI server chạy trên port 8000
- Endpoint `/chat` sẵn sàng nhận request
- Các dependencies (Qdrant, Ollama) chưa được gọi (lazy loading)

---

### **Bước 1: User Gửi Request (Input)**

**Input từ User:**
```json
POST http://localhost:8000/chat
{
  "question": "Bài thuốc trong tài liệu đề cập đến là gì?",
  "top_k": 5
}
```

**Code xử lý:**
```python
# app/api.py - Line 18-19
@app.post("/chat")
def chat(req: ChatRequest):  # req.question = "Bài thuốc trong tài liệu đề cập đến là gì?"
```

**Giải thích:**
- FastAPI tự động parse JSON request thành `ChatRequest` object
- `req.question = "Bài thuốc trong tài liệu đề cập đến là gì?"`
- `req.top_k = 5` (default nếu không chỉ định)

---

### **Bước 2: Guardrail Check (Kiểm Tra An Toàn)**

**Code:**
```python
# app/api.py - Line 21
guardrail_msg = medical_guardrail(req.question)
```

**Xử lý trong `medical_guardrail()`:**
```python
# app/utils/guardrail.py
FORBIDDEN_KEYWORDS = [
    "chẩn đoán",
    "điều trị",
    "uống thuốc",
    "liều lượng",
    "thay thế bác sĩ"
]

def medical_guardrail(question: str):
    # Kiểm tra từng keyword
    for kw in FORBIDDEN_KEYWORDS:
        if kw in question.lower():  # "bài thuốc" không có trong list
            return "Tôi không thể đưa ra chẩn đoán..."
    return None  # ✅ Không có keyword cấm
```

**Kết quả:**
- `guardrail_msg = None` (không có keyword cấm)
- Câu hỏi hợp lệ, tiếp tục xử lý

**Tại sao pass?**
- Câu hỏi "Bài thuốc trong tài liệu đề cập đến là gì?" không chứa keywords cấm
- Đây là câu hỏi tra cứu thông tin, không phải yêu cầu chẩn đoán/điều trị

---

### **Bước 3: Retrieval (Tìm Kiếm Tài Liệu)**

**Code:**
```python
# app/api.py - Line 24
results = retrieve_chunks(req.question, top_k=req.top_k)
```

#### **3.1. Embedding Câu Hỏi**

**Code:**
```python
# app/utils/retriever.py - Line 8-12
embeddings = get_embeddings(device="cpu")  # Load model BAAI/bge-small-en-v1.5
query_vector = embeddings.embed_query(question)
```

**Xử lý:**
```
Input: "Bài thuốc trong tài liệu đề cập đến là gì?"
    ↓ Tokenization
Tokens: ["Bài", "thuốc", "trong", "tài", "liệu", "đề", "cập", "đến", "là", "gì"]
    ↓ Embedding Model (BAAI/bge-small-en-v1.5)
    ↓ Neural Network Processing
    ↓ Softmax
Output: query_vector = [0.12, -0.45, 0.78, ..., 0.23]  (384 số thực)
```

**Config ảnh hưởng:**
- Model: `BAAI/bge-small-en-v1.5` (384 dimensions)
- Device: `cpu` (cho retrieval real-time)
- Normalize: `True` (vectors có độ dài = 1.0)

#### **3.2. Query Vector Database**

**Code:**
```python
# app/utils/retriever.py - Line 14-25
client = QdrantClient(url="http://qdrant:6333")
response = client.query_points(
    collection_name="diabetes_docs",
    query=query_vector,  # Vector của câu hỏi
    limit=5,  # top_k = 5
    with_payload=True,
    with_vectors=False
)
```

**Xử lý trong Qdrant:**
```
1. Tính cosine similarity giữa query_vector và tất cả vectors trong collection
2. Sắp xếp theo similarity score (giảm dần)
3. Lấy top 5 chunks có score cao nhất
```

**Kết quả giả định (ví dụ):**
```python
results = [
    ScoredPoint(
        id=42,
        score=0.89,  # Rất liên quan
        payload={
            "text": "Bài thuốc Thập vị giáng đường phương được đề cập trong tài liệu...",
            "page": 15,
            "source": "tieuduong.pdf"
        }
    ),
    ScoredPoint(
        id=43,
        score=0.85,
        payload={
            "text": "Thập vị giáng đường phương bao gồm các vị thuốc...",
            "page": 15,
            "source": "tieuduong.pdf"
        }
    ),
    ScoredPoint(
        id=44,
        score=0.78,
        payload={
            "text": "Cách sử dụng bài thuốc Thập vị giáng đường phương...",
            "page": 16,
            "source": "tieuduong.pdf"
        }
    ),
    ScoredPoint(
        id=45,
        score=0.72,
        payload={
            "text": "Các bài thuốc khác trong điều trị tiểu đường...",
            "page": 17,
            "source": "tieuduong.pdf"
        }
    ),
    ScoredPoint(
        id=46,
        score=0.68,
        payload={
            "text": "Lưu ý khi sử dụng thuốc điều trị tiểu đường...",
            "page": 18,
            "source": "tieuduong.pdf"
        }
    )
]
```

**Tại sao retrieve được các chunks này?**
- Embedding model đã học: "bài thuốc" → semantic meaning → tìm chunks về thuốc
- Cosine similarity cao (0.68-0.89) → Chunks liên quan đến câu hỏi
- Top-k = 5 → Lấy 5 chunks có score cao nhất

---

### **Bước 4: Format Context và Sources**

**Code:**
```python
# app/api.py - Line 26
contexts, sources = format_context_with_sources(results)
```

**Xử lý:**
```python
# app/utils/context_formatter.py
contexts = []
sources = []

for r in results:
    text = r.payload.get("text")
    page = r.payload.get("page")
    source = r.payload.get("source")
    
    contexts.append(text)  # Lấy text của mỗi chunk
    sources.append({"page": page, "source": source})  # Lấy metadata
```

**Kết quả:**
```python
contexts = [
    "Bài thuốc Thập vị giáng đường phương được đề cập trong tài liệu...",
    "Thập vị giáng đường phương bao gồm các vị thuốc...",
    "Cách sử dụng bài thuốc Thập vị giáng đường phương...",
    "Các bài thuốc khác trong điều trị tiểu đường...",
    "Lưu ý khi sử dụng thuốc điều trị tiểu đường..."
]

sources = [
    {"page": 15, "source": "tieuduong.pdf"},
    {"page": 15, "source": "tieuduong.pdf"},
    {"page": 16, "source": "tieuduong.pdf"},
    {"page": 17, "source": "tieuduong.pdf"},
    {"page": 18, "source": "tieuduong.pdf"}
]
```

---

### **Bước 5: Build Prompt**

**Code:**
```python
# app/api.py - Line 29
prompt = build_prompt(req.question, contexts)
```

**Xử lý:**
```python
# app/utils/prompt.py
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
{req.question}

TRẢ LỜI:
"""
```

**Prompt cuối cùng (ví dụ):**
```
Bạn là trợ lý y tế.
Chỉ sử dụng thông tin trong TÀI LIỆU dưới đây.
Không suy đoán, không dùng kiến thức bên ngoài.
Không tạo nguồn trích dẫn.

=====================
TÀI LIỆU:
- Bài thuốc Thập vị giáng đường phương được đề cập trong tài liệu...

- Thập vị giáng đường phương bao gồm các vị thuốc...

- Cách sử dụng bài thuốc Thập vị giáng đường phương...

- Các bài thuốc khác trong điều trị tiểu đường...

- Lưu ý khi sử dụng thuốc điều trị tiểu đường...
=====================

CÂU HỎI:
Bài thuốc trong tài liệu đề cập đến là gì?

TRẢ LỜI:
```

**Tại sao prompt này?**
- System role: "Trợ lý y tế" → Định hướng tone
- Instructions: "Chỉ sử dụng thông tin trong TÀI LIỆU" → Giảm hallucination
- Context: 5 chunks liên quan → Cung cấp đủ thông tin
- Question: Câu hỏi gốc → LLM biết cần trả lời gì

---

### **Bước 6: LLM Generation (Tạo Câu Trả Lời)**

**Code:**
```python
# app/api.py - Line 32
answer = generate_answer(prompt)
```

#### **6.1. Kiểm Tra Ollama Service**

**Code:**
```python
# app/llm/ollama_llm.py - Line 61-66
wait_for_ollama()  # Đợi service sẵn sàng
ensure_model_exists()  # Đảm bảo model qwen2.5:7b đã được pull
```

**Xử lý:**
- Check Ollama service tại `http://ollama:11434`
- Check model `qwen2.5:7b` đã có chưa
- Nếu chưa có → Auto-pull model

#### **6.2. Gọi Ollama API**

**Code:**
```python
# app/llm/ollama_llm.py - Line 69-80
response = requests.post(
    "http://ollama:11434/api/generate",
    json={
        "model": "qwen2.5:7b",
        "prompt": prompt,  # Prompt đã build ở bước 5
        "stream": False,
        "options": {
            "temperature": 0.2,  # Thấp → Chính xác, ít sáng tạo
            "top_p": 0.9         # Vừa → Đa dạng vừa phải
        }
    },
    timeout=180
)
```

#### **6.3. LLM Xử Lý Prompt**

**Trong Ollama (qwen2.5:7b model):**

**Input:**
```
Prompt (như ở bước 5) với context về "Thập vị giáng đường phương"
```

**Xử lý:**
```
1. Tokenization: Chia prompt thành tokens
2. Embedding: Chuyển tokens thành vectors
3. Transformer layers: Xử lý qua các attention layers
4. Output logits: Tính xác suất cho mỗi từ tiếp theo
5. Sampling với top_p=0.9, temperature=0.2:
   - Chọn từ trong nucleus (top 90% tích lũy)
   - Temperature thấp → Ưu tiên từ có xác suất cao
   - Generate từng từ cho đến khi hoàn thành
```

**Output từ LLM:**
```
"Bài thuốc là Thập vị giáng đường phương"
```

**Tại sao output này?**

1. **Context có thông tin:**
   - Chunk 1: "Bài thuốc Thập vị giáng đường phương được đề cập..."
   - Chunk 2: "Thập vị giáng đường phương bao gồm..."
   - → LLM thấy rõ tên bài thuốc trong context

2. **Prompt instructions:**
   - "Chỉ sử dụng thông tin trong TÀI LIỆU" → LLM không suy đoán
   - "Không tạo nguồn trích dẫn" → LLM trả lời trực tiếp, không cite

3. **Temperature = 0.2 (thấp):**
   - Ưu tiên từ có xác suất cao → Trả lời chính xác, ít sáng tạo
   - "Thập vị giáng đường phương" có xác suất cao trong context

4. **Top_p = 0.9:**
   - Chọn từ trong top 90% tích lũy → Đủ đa dạng nhưng vẫn chính xác
   - Không chọn từ ngẫu nhiên → Tránh hallucination

5. **Model qwen2.5:7b:**
   - Tốt với tiếng Việt
   - Hiểu được context và trả lời chính xác

**Quá trình generate (giả định):**
```
Token 1: "Bài" (xác suất cao từ context)
Token 2: "thuốc" (xác suất cao, tiếp theo "Bài")
Token 3: "là" (xác suất cao, pattern "X là Y")
Token 4: "Thập" (xác suất cao từ context)
Token 5: "vị" (xác suất cao, tiếp theo "Thập")
Token 6: "giáng" (xác suất cao từ context)
Token 7: "đường" (xác suất cao, tiếp theo "giáng")
Token 8: "phương" (xác suất cao, hoàn thành tên bài thuốc)
→ Stop (hoàn thành câu)
```

---

### **Bước 7: Format Response (Output)**

**Code:**
```python
# app/api.py - Line 34-42
if guardrail_msg:  # guardrail_msg = None → Không vào đây
    answer = guardrail_msg + "\n\n" + answer

return {
    "question": req.question,
    "answer": answer,
    "sources": sources
}
```

**Output cuối cùng:**
```json
{
  "question": "Bài thuốc trong tài liệu đề cập đến là gì?",
  "answer": "Bài thuốc là Thập vị giáng đường phương",
  "sources": [
    {"page": 15, "source": "tieuduong.pdf"},
    {"page": 15, "source": "tieuduong.pdf"},
    {"page": 16, "source": "tieuduong.pdf"},
    {"page": 17, "source": "tieuduong.pdf"},
    {"page": 18, "source": "tieuduong.pdf"}
  ]
}
```

---

### **Tóm Tắt Luồng Chương Trình**

```
┌─────────────────────────────────────────────────────────────┐
│ 1. User Request                                            │
│    Input: {"question": "Bài thuốc...", "top_k": 5}        │
└────────────────────┬──────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. Guardrail Check                                          │
│    Check keywords cấm → Pass (không có keyword cấm)      │
└────────────────────┬──────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. Retrieval                                               │
│    3.1. Embed question → query_vector (384 dim)            │
│    3.2. Query Qdrant → Top 5 chunks (score: 0.68-0.89)     │
└────────────────────┬──────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. Format Context                                          │
│    Extract text + metadata từ 5 chunks                      │
└────────────────────┬──────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ 5. Build Prompt                                             │
│    System role + Instructions + Context + Question          │
└────────────────────┬──────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ 6. LLM Generation                                           │
│    6.1. Check Ollama service                                │
│    6.2. Call Ollama API (qwen2.5:7b, temp=0.2, top_p=0.9)  │
│    6.3. LLM process → Generate answer                       │
└────────────────────┬──────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ 7. Format Response                                          │
│    Output: {"question": "...", "answer": "...", "sources": [...]} │
└─────────────────────────────────────────────────────────────┘
```

---

### **Tại Sao Với Config Hiện Tại Lại Có Output Đó?**

#### **Config Hiện Tại:**
- **Embedding:** `BAAI/bge-small-en-v1.5` (384 dim, CPU)
- **Retrieval:** `top_k = 5`, Cosine similarity
- **LLM:** `qwen2.5:7b`, `temperature = 0.2`, `top_p = 0.9`
- **Prompt:** System role + Instructions strict

#### **Phân Tích Output: "Bài thuốc là Thập vị giáng đường phương"**

**1. Tại sao ngắn gọn?**
- ✅ **Temperature = 0.2 (thấp):** Ưu tiên câu trả lời ngắn gọn, chính xác
- ✅ **Prompt instruction:** "Không tạo nguồn trích dẫn" → Trả lời trực tiếp
- ✅ **Context rõ ràng:** Chunk đầu tiên đã có tên bài thuốc → LLM chỉ cần extract

**2. Tại sao chính xác?**
- ✅ **Retrieval tốt:** Top 5 chunks đều về "Thập vị giáng đường phương" (score 0.68-0.89)
- ✅ **Context đầy đủ:** Có đủ thông tin về bài thuốc trong context
- ✅ **Temperature thấp:** Giảm hallucination, chỉ dùng thông tin trong context

**3. Tại sao không có thêm thông tin?**
- ✅ **Top_k = 5:** Chỉ lấy 5 chunks → Focus vào thông tin chính
- ✅ **Prompt strict:** "Chỉ sử dụng thông tin trong TÀI LIỆU" → LLM không thêm thông tin ngoài
- ✅ **Top_p = 0.9:** Đủ đa dạng nhưng không quá random → Tránh thêm thông tin không cần thiết

**4. Tại sao format này?**
- ✅ **Model qwen2.5:7b:** Tốt với tiếng Việt, hiểu pattern "X là Y"
- ✅ **Context format:** Chunks được format rõ ràng → LLM dễ extract
- ✅ **Question format:** "là gì?" → Pattern câu hỏi rõ ràng → Trả lời ngắn gọn

**Nếu thay đổi config:**

**Với temperature = 0.8 (cao):**
```
Output có thể: "Bài thuốc trong tài liệu đề cập đến là Thập vị giáng đường phương. 
               Bài thuốc này bao gồm các vị thuốc như... và được sử dụng để..."
→ Dài hơn, có thể thêm thông tin không cần thiết
```

**Với top_k = 10 (nhiều chunks):**
```
Output có thể: "Bài thuốc là Thập vị giáng đường phương. Ngoài ra còn có các 
               bài thuốc khác như..." 
→ Có thể thêm thông tin về các bài thuốc khác (noise)
```

**Với top_p = 0.5 (restrictive):**
```
Output có thể: "Bài thuốc là Thập vị giáng đường phương"
→ Giống output hiện tại, nhưng có thể thiếu đa dạng trong cách diễn đạt
```

---

### **Kết Luận**

Với config hiện tại:
- ✅ **Retrieval chính xác:** Top 5 chunks liên quan (score cao)
- ✅ **LLM chính xác:** Temperature thấp, top_p vừa phải
- ✅ **Prompt strict:** Giảm hallucination
- ✅ **Output ngắn gọn, chính xác:** Phù hợp với câu hỏi đơn giản

→ Output "Bài thuốc là Thập vị giáng đường phương" là **hợp lý và chính xác** với config hiện tại.

---

## 📚 Khái Niệm Cơ Bản

### 🔹 **Tại Sao Cần Chunk (Chia Nhỏ Tài Liệu)?**

**Chunk** là việc chia tài liệu dài thành các đoạn nhỏ hơn. Đây là bước quan trọng trong RAG system.

#### **Vấn Đề Khi Không Chunk:**

1. **Tài liệu quá dài:**
   ```
   Tài liệu PDF: 100 trang (50,000 ký tự)
   → Nếu không chunk: Phải embed toàn bộ 50,000 ký tự thành 1 vector
   → Khi user hỏi: "Triệu chứng là gì?"
   → System phải tìm trong 50,000 ký tự → Rất kém chính xác
   ```

2. **Retrieval kém chính xác:**
   - Vector của toàn bộ tài liệu quá "tổng quát"
   - Không thể tìm được đoạn cụ thể liên quan đến câu hỏi
   - Ví dụ: Câu hỏi về "triệu chứng" nhưng vector chứa cả "điều trị", "phòng ngừa" → similarity thấp

3. **Tốn token LLM:**
   - LLM có giới hạn context window (ví dụ: 32K tokens)
   - Nếu gửi toàn bộ tài liệu → tốn token, có thể vượt limit
   - Chỉ cần gửi phần liên quan → tiết kiệm và chính xác hơn

#### **Giải Pháp: Chunking**

```
Tài liệu 100 trang (50,000 ký tự)
    ↓ CHUNKING
Chunk 1: "Triệu chứng của bệnh tiểu đường..." (500 ký tự)
Chunk 2: "Các phương pháp điều trị..." (500 ký tự)
Chunk 3: "Chế độ ăn uống cho bệnh nhân..." (500 ký tự)
... (100 chunks)

→ Mỗi chunk được embed thành 1 vector riêng
→ Khi user hỏi "triệu chứng là gì?"
→ System tìm chunk về "triệu chứng" → Chính xác hơn nhiều!
```

#### **Lợi Ích Của Chunking:**

✅ **Retrieval chính xác hơn:**
- Mỗi chunk có vector riêng, đại diện cho nội dung cụ thể
- Dễ tìm được đoạn liên quan nhất

✅ **Tiết kiệm token:**
- Chỉ gửi top-k chunks liên quan cho LLM
- Thay vì gửi toàn bộ tài liệu

✅ **Tốc độ nhanh hơn:**
- Embedding chunks nhỏ nhanh hơn embedding toàn bộ
- Vector search trong database nhỏ hơn, nhanh hơn

✅ **Dễ quản lý:**
- Có thể track source (chunk nào từ trang nào)
- Dễ update/delete từng phần

---

### 🔹 **Chunk Overlap (Chồng Chéo) Là Gì?**

**Chunk Overlap** là số ký tự được lặp lại giữa các chunks liên tiếp.

#### **Ví Dụ Cụ Thể:**

**Tài liệu gốc:**
```
"Bệnh tiểu đường có nhiều triệu chứng. Triệu chứng phổ biến nhất là khát nước 
và đi tiểu nhiều. Ngoài ra, bệnh nhân còn cảm thấy mệt mỏi, sụt cân không rõ 
nguyên nhân. Việc chẩn đoán sớm rất quan trọng để điều trị hiệu quả."
```

**Không có overlap (overlap = 0):**
```
Chunk 1: "Bệnh tiểu đường có nhiều triệu chứng. Triệu chứng phổ biến nhất là khát nước và đi tiểu nhiều. Ngoài ra, bệnh nhân còn cảm thấy mệt mỏi, sụt cân không rõ nguyên nhân."
Chunk 2: "Việc chẩn đoán sớm rất quan trọng để điều trị hiệu quả."
```
❌ **Vấn đề:** Chunk 2 bị cắt đứt, mất context từ chunk 1

**Có overlap (overlap = 100 ký tự):**
```
Chunk 1: "Bệnh tiểu đường có nhiều triệu chứng. Triệu chứng phổ biến nhất là khát nước và đi tiểu nhiều. Ngoài ra, bệnh nhân còn cảm thấy mệt mỏi, sụt cân không rõ nguyên nhân."
Chunk 2: "...bệnh nhân còn cảm thấy mệt mỏi, sụt cân không rõ nguyên nhân. Việc chẩn đoán sớm rất quan trọng để điều trị hiệu quả."
```
✅ **Lợi ích:** Chunk 2 giữ được context từ chunk 1

#### **Tại Sao Cần Overlap?**

1. **Tránh mất thông tin ở ranh giới:**
   ```
   Không overlap:
   Chunk 1: "...điều trị bằng thuốc metformin"
   Chunk 2: "và insulin. Liều lượng khuyến nghị..."
   → Mất thông tin: "và insulin" bị tách rời
   
   Có overlap:
   Chunk 1: "...điều trị bằng thuốc metformin và insulin"
   Chunk 2: "metformin và insulin. Liều lượng khuyến nghị..."
   → Giữ được context đầy đủ
   ```

2. **Đảm bảo context liên tục:**
   - Câu văn/đoạn văn không bị cắt đứt
   - LLM hiểu được mối liên hệ giữa các chunks

3. **Tăng khả năng retrieval:**
   - Nếu câu hỏi liên quan đến phần ranh giới
   - Có thể tìm thấy trong cả 2 chunks (với overlap)
   - Tăng độ chính xác

#### **Overlap Bao Nhiêu Là Đủ?**

- **Quá ít (< 10% chunk_size):** Vẫn có thể mất thông tin
- **Vừa đủ (15-25% chunk_size):** ✅ **Khuyến nghị**
  - Với chunk_size=500 → overlap=75-125 ký tự
  - Hiện tại: 100 ký tự (20%) → Tốt ✅
- **Quá nhiều (> 30%):** 
  - Tốn storage (lưu trùng lặp)
  - Tốn token khi gửi cho LLM
  - Không cần thiết

---

### 🔹 **Cosine Similarity (Độ Tương Đồng Cosine) Là Gì?**

**Cosine Similarity** là cách đo độ giống nhau giữa 2 vectors bằng cách tính góc giữa chúng.

#### **Vector Embedding Là Gì?**

Khi embed text thành vector:
```
Text: "Triệu chứng của bệnh tiểu đường"
    ↓ Embedding Model
Vector: [0.12, -0.45, 0.78, ..., 0.23]  (384 số thực)
```

Mỗi text được biểu diễn thành một điểm trong không gian 384 chiều.

#### **Cosine Similarity Hoạt Động Như Thế Nào?**

**Công thức:**
```
Cosine Similarity = (A · B) / (||A|| × ||B||)
                  = cos(θ)

Trong đó:
- A · B = dot product (tích vô hướng)
- ||A|| = độ dài vector A
- θ = góc giữa 2 vectors
```

**Ví dụ trực quan (2D):**
```
Vector A (câu hỏi):     [1, 0]  → "triệu chứng"
Vector B (chunk 1):     [0.7, 0.7]  → "triệu chứng bệnh tiểu đường"
Vector C (chunk 2):     [0, 1]  → "điều trị bệnh"

Cosine(A, B) = cos(45°) = 0.707  → Rất giống nhau ✅
Cosine(A, C) = cos(90°) = 0.0    → Không liên quan ❌
```

#### **Tại Sao Dùng Cosine Thay Vì Euclidean Distance?**

**Euclidean Distance (Khoảng cách Euclid):**
```
Distance = √[(x₁-x₂)² + (y₁-y₂)² + ...]
```
- Đo khoảng cách tuyệt đối
- ❌ **Vấn đề:** Vectors có độ dài khác nhau → so sánh không công bằng

**Cosine Similarity:**
```
Similarity = cos(θ) = (A · B) / (||A|| × ||B||)
```
- Đo góc giữa 2 vectors (bỏ qua độ dài)
- ✅ **Ưu điểm:** 
  - Normalize về độ dài → so sánh công bằng
  - Phù hợp cho text embeddings (đã normalize)
  - Range: -1 đến 1 (1 = giống nhất, 0 = không liên quan)

#### **Ví Dụ So Sánh:**

```
Câu hỏi: "Triệu chứng là gì?"
    ↓ Embed
Vector A: [0.5, 0.5, 0.5, ...] (độ dài = 1.0 sau normalize)

Chunk 1: "Triệu chứng của bệnh tiểu đường..."
    ↓ Embed  
Vector B: [0.6, 0.4, 0.5, ...] (độ dài = 1.0 sau normalize)

Chunk 2: "Điều trị bằng thuốc..."
    ↓ Embed
Vector C: [0.1, 0.9, 0.0, ...] (độ dài = 1.0 sau normalize)

Cosine(A, B) = 0.95  → Rất giống nhau ✅ (chọn chunk này)
Cosine(A, C) = 0.20  → Không liên quan ❌
```

#### **Tại Sao Normalize Embeddings?**

Trong code: `normalize_embeddings: True`

**Lợi ích:**
- ✅ Tất cả vectors có độ dài = 1
- ✅ Cosine similarity = dot product (nhanh hơn)
- ✅ Kết quả chính xác hơn
- ✅ Tốc độ tính toán nhanh hơn

**Không normalize:**
```
Vector A: [1, 2, 3] (độ dài = 3.74)
Vector B: [2, 4, 6] (độ dài = 7.48)
→ Cosine phải tính độ dài mỗi lần → chậm hơn
```

**Có normalize:**
```
Vector A: [0.27, 0.53, 0.80] (độ dài = 1.0)
Vector B: [0.27, 0.53, 0.80] (độ dài = 1.0)
→ Cosine = dot product → nhanh hơn
```

#### **Khi Nào Dùng Cosine vs Euclidean?**

| Metric | Khi Nào Dùng | Ví Dụ |
|--------|--------------|-------|
| **Cosine** | Text embeddings (đã normalize) | ✅ **Dùng trong project này** |
| **Euclidean** | Vectors chưa normalize, cần đo khoảng cách tuyệt đối | Coordinates, features |
| **Dot Product** | Vectors đã normalize, cần tốc độ | Fast similarity search |

---

### 🔹 **Top-K và Top-P: Sampling Parameters**

**Lưu ý quan trọng:** `top_k` và `top_p` là 2 khái niệm khác nhau, được dùng ở 2 giai đoạn khác nhau trong RAG pipeline!

---

#### **1. Top-K trong Retrieval (Tìm Kiếm Tài Liệu)**

**Top-K** trong retrieval là số lượng chunks (đoạn tài liệu) được lấy về từ vector database.

**Vị trí trong code:** `app/utils/retriever.py`
```python
def retrieve_chunks(question: str, top_k: int = 5):
    # Lấy top_k chunks có similarity cao nhất
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k  # ← Đây là top_k
    )
```

#### **Ví Dụ Minh Họa Top-K trong Retrieval:**

**Câu hỏi:** "Triệu chứng của bệnh tiểu đường là gì?"

**Kết quả từ Vector Database (sắp xếp theo similarity score):**
```
Chunk 1: "Triệu chứng của bệnh tiểu đường bao gồm khát nước, đi tiểu nhiều..."
   → Score: 0.92 ✅

Chunk 2: "Các dấu hiệu ban đầu của bệnh tiểu đường thường là..."
   → Score: 0.88 ✅

Chunk 3: "Bệnh nhân tiểu đường thường cảm thấy mệt mỏi và sụt cân..."
   → Score: 0.85 ✅

Chunk 4: "Điều trị bệnh tiểu đường bằng thuốc metformin..."
   → Score: 0.65 ⚠️

Chunk 5: "Chế độ ăn uống cho bệnh nhân tiểu đường..."
   → Score: 0.62 ⚠️

Chunk 6: "Phòng ngừa bệnh tiểu đường bằng tập thể dục..."
   → Score: 0.45 ❌

Chunk 7: "Lịch sử nghiên cứu về bệnh tiểu đường..."
   → Score: 0.30 ❌
```

**Với top_k = 3:**
```
✅ Lấy về: Chunk 1, 2, 3 (3 chunks liên quan nhất)
❌ Bỏ qua: Chunk 4, 5, 6, 7 (không liên quan hoặc ít liên quan)
```
- ✅ **Ưu điểm:** Focus vào thông tin liên quan nhất, ít noise
- ✅ **Tiết kiệm token:** Chỉ gửi 3 chunks cho LLM
- ⚠️ **Nhược điểm:** Có thể thiếu context nếu câu hỏi phức tạp

**Với top_k = 5:**
```
✅ Lấy về: Chunk 1, 2, 3, 4, 5
❌ Bỏ qua: Chunk 6, 7
```
- ✅ **Ưu điểm:** Đầy đủ context hơn, có thể cover nhiều khía cạnh
- ⚠️ **Nhược điểm:** Có thể có noise (Chunk 4, 5 về điều trị/ăn uống, không phải triệu chứng)

**Với top_k = 7:**
```
✅ Lấy về: Tất cả chunks
```
- ❌ **Nhược điểm:** Nhiều noise (Chunk 6, 7 không liên quan)
- ❌ **Tốn token:** Gửi quá nhiều context cho LLM
- ❌ **Confuse LLM:** LLM có thể bị rối với quá nhiều thông tin

#### **Bảng So Sánh Top-K trong Retrieval:**

| Top-K | Chunks Lấy Về | Ưu Điểm | Nhược Điểm | Khi Nào Dùng |
|-------|---------------|---------|------------|--------------|
| **1-3** | Rất ít | Focus cao, ít noise, tiết kiệm token | Có thể thiếu context | Câu hỏi đơn giản, cụ thể |
| **5** | Vừa phải | ✅ **Cân bằng tốt** | Có thể có một chút noise | ✅ **Khuyến nghị chung** |
| **7-10** | Nhiều | Đầy đủ context, cover nhiều khía cạnh | Nhiều noise, tốn token | Câu hỏi phức tạp, cần tổng hợp |
| **15+** | Rất nhiều | Rất đầy đủ | Quá nhiều noise, confuse LLM | ❌ Không khuyến nghị |

#### **Ví Dụ Thực Tế với Câu Hỏi Khác Nhau:**

**Câu hỏi đơn giản:** "Triệu chứng là gì?"
- `top_k = 3` ✅ → Đủ, focus vào triệu chứng
- `top_k = 5` ✅ → Vẫn tốt, có thể có thêm context
- `top_k = 10` ❌ → Quá nhiều, có noise về điều trị/phòng ngừa

**Câu hỏi phức tạp:** "Tôi muốn biết về triệu chứng, nguyên nhân, và cách phòng ngừa bệnh tiểu đường"
- `top_k = 3` ❌ → Thiếu, chỉ có triệu chứng
- `top_k = 5` ⚠️ → Có thể đủ, nhưng hơi ít
- `top_k = 7-10` ✅ → Đủ để cover cả 3 khía cạnh

---

#### **2. Top-P (Nucleus Sampling) trong LLM Generation**

**Top-P** (còn gọi là **Nucleus Sampling**) là phương pháp chọn từ tiếp theo khi LLM generate text. Nó chọn từ các từ có xác suất tích lũy đạt ngưỡng P.

**Vị trí trong code:** `app/llm/ollama_llm.py`
```python
response = requests.post(
    OLLAMA_GENERATE_URL,
    json={
        "model": MODEL_NAME,
        "prompt": prompt,
        "options": {
            "temperature": 0.2,
            "top_p": 0.9  # ← Đây là top_p
        }
    }
)
```

#### **Top-P Hoạt Động Như Thế Nào?**

Để hiểu Top-P, chúng ta cần hiểu 3 bước:
1. **LLM tính xác suất từ tiếp theo như thế nào?**
2. **Tích lũy (Cumulative Probability) là gì?**
3. **Nucleus Sampling hoạt động ra sao?**

---

##### **Bước 1: LLM Tính Xác Suất Từ Tiếp Theo**

**Câu hỏi:** Tại sao LLM có thể tính được xác suất từ tiếp theo?

**Trả lời:** LLM là một mạng neural network đã được train trên hàng tỷ câu văn. Nó học được pattern: "Sau câu này, từ nào thường xuất hiện?"

**Quá trình tính toán:**

**Input:** "Bệnh tiểu đường có nhiều..."

**Bước 1: Tokenization (Chia thành tokens)**
```
"Bệnh tiểu đường có nhiều" 
    ↓ Tokenize
["Bệnh", "tiểu", "đường", "có", "nhiều"]
```

**Bước 2: Embedding (Chuyển thành số)**
```
Mỗi token → Vector số (ví dụ: 768 chiều)
["Bệnh"] → [0.12, -0.45, 0.78, ..., 0.23]
["tiểu"] → [0.34, 0.56, -0.12, ..., 0.45]
...
```

**Bước 3: Neural Network Processing**
```
Input vectors → Transformer layers (attention, feedforward)
    ↓
Hidden states (biểu diễn ngữ cảnh)
    ↓
Output logits (scores cho mỗi từ trong vocabulary)
```

**Bước 4: Softmax (Chuyển scores thành xác suất)**
```
Vocabulary có ~50,000 từ (tiếng Việt + tiếng Anh)

Logits (scores thô):
"triệu chứng"     → logit = 2.5
"nguyên nhân"     → logit = 2.0
"biến chứng"      → logit = 1.5
"phương pháp"     → logit = 1.2
"điều trị"        → logit = 0.8
"phòng ngừa"      → logit = 0.5
"lịch sử"         → logit = 0.3
"nghiên cứu"      → logit = 0.1
... (hàng nghìn từ khác với logit rất thấp, ví dụ: -5.0, -10.0)

    ↓ Softmax (công thức: exp(logit) / sum(exp(all_logits)))

Xác suất (probabilities):
"triệu chứng"     → 35% (0.35) = exp(2.5) / sum(all_exp)
"nguyên nhân"     → 25% (0.25) = exp(2.0) / sum(all_exp)
"biến chứng"      → 15% (0.15) = exp(1.5) / sum(all_exp)
"phương pháp"     → 10% (0.10) = exp(1.2) / sum(all_exp)
"điều trị"        → 5%  (0.05) = exp(0.8) / sum(all_exp)
"phòng ngừa"      → 3%  (0.03) = exp(0.5) / sum(all_exp)
"lịch sử"         → 2%  (0.02) = exp(0.3) / sum(all_exp)
"nghiên cứu"      → 1%  (0.01) = exp(0.1) / sum(all_exp)
... (các từ khác: tổng ~4%)
```

**Tại sao tính được?**
- ✅ LLM đã học từ hàng tỷ câu văn: "Bệnh X có nhiều Y" → Y thường là gì?
- ✅ Neural network học được pattern: Context → Next word probability
- ✅ Softmax đảm bảo tổng xác suất = 100%

---

##### **Bước 2: Tích Lũy (Cumulative Probability) Là Gì?**

**Tích lũy** là tổng xác suất từ đầu đến từ hiện tại (sắp xếp theo xác suất giảm dần).

**Ví dụ tính toán chi tiết:**

**Bước 1: Sắp xếp theo xác suất giảm dần**
```
Từ                | Xác suất | 
------------------|----------|
"triệu chứng"     | 35%      |
"nguyên nhân"     | 25%      |
"biến chứng"      | 15%      |
"phương pháp"     | 10%      |
"điều trị"        | 5%       |
"phòng ngừa"      | 3%       |
"lịch sử"         | 2%       |
"nghiên cứu"      | 1%       |
... (các từ khác) | 4%       |
TỔNG              | 100%     |
```

**Bước 2: Tính tích lũy từ trên xuống**
```
Từ                | Xác suất | Tích lũy (Cumulative) | Giải thích
-------------------|----------|----------------------|------------------
"triệu chứng"     | 35%      | 35%                  | = 35%
"nguyên nhân"     | 25%      | 60%                  | = 35% + 25%
"biến chứng"      | 15%      | 75%                  | = 60% + 15%
"phương pháp"     | 10%      | 85%                  | = 75% + 10%
"điều trị"        | 5%       | 90%                  | = 85% + 5%
"phòng ngừa"      | 3%       | 93%                  | = 90% + 3%
"lịch sử"         | 2%       | 95%                  | = 93% + 2% ✅
"nghiên cứu"      | 1%       | 96%                  | = 95% + 1%
... (các từ khác) | 4%       | 100%                 | = 96% + 4%
```

**Giải thích "lịch sử" 2% → tích lũy 95%:**
- "lịch sử" có xác suất **2%** (riêng lẻ)
- Nhưng tích lũy đến "lịch sử" là **95%** vì:
  - Tích lũy = Tổng xác suất của tất cả từ trước đó + xác suất của "lịch sử"
  - = 35% + 25% + 15% + 10% + 5% + 3% + 2% = **95%**

**Ý nghĩa của tích lũy:**
- Tích lũy 95% = "95% khả năng từ tiếp theo nằm trong tập {triệu chứng, nguyên nhân, biến chứng, phương pháp, điều trị, phòng ngừa, lịch sử}"
- Chỉ còn 5% khả năng là các từ khác (nghiên cứu, và hàng nghìn từ khác)

---

##### **Bước 3: Nucleus Sampling (Top-P) Hoạt Động**

**Ý tưởng:** Thay vì chọn từ tất cả vocabulary (50,000 từ), chỉ chọn từ các từ có xác suất tích lũy ≤ P.

**Với top_p = 0.9 (90%):**

**Bước 1: Tìm "nucleus" (hạt nhân)**
```
Từ                | Xác suất | Tích lũy | Trong nucleus?
-------------------|----------|----------|---------------
"triệu chứng"     | 35%      | 35%      | ✅ (35% ≤ 90%)
"nguyên nhân"     | 25%      | 60%      | ✅ (60% ≤ 90%)
"biến chứng"      | 15%      | 75%      | ✅ (75% ≤ 90%)
"phương pháp"     | 10%      | 85%      | ✅ (85% ≤ 90%)
"điều trị"        | 5%       | 90%      | ✅ (90% ≤ 90%) ✅ Dừng ở đây!
"phòng ngừa"      | 3%       | 93%      | ❌ (93% > 90%) - Bỏ qua
"lịch sử"         | 2%       | 95%      | ❌ (95% > 90%) - Bỏ qua
"nghiên cứu"      | 1%       | 96%      | ❌ (96% > 90%) - Bỏ qua
... (các từ khác) | 4%       | 100%     | ❌ (100% > 90%) - Bỏ qua
```

**Bước 2: Renormalize xác suất trong nucleus**
```
Tập nucleus: {"triệu chứng", "nguyên nhân", "biến chứng", "phương pháp", "điều trị"}
Tổng xác suất trong nucleus: 35% + 25% + 15% + 10% + 5% = 90%

Renormalize (chia lại để tổng = 100%):
"triệu chứng"     → 35% / 90% = 38.9%
"nguyên nhân"     → 25% / 90% = 27.8%
"biến chứng"      → 15% / 90% = 16.7%
"phương pháp"     → 10% / 90% = 11.1%
"điều trị"        → 5% / 90% = 5.6%
Tổng = 100% ✅
```

**Bước 3: Sample từ nucleus**
```
Chọn ngẫu nhiên từ nucleus theo xác suất đã renormalize:
- 38.9% khả năng chọn "triệu chứng"
- 27.8% khả năng chọn "nguyên nhân"
- 16.7% khả năng chọn "biến chứng"
- 11.1% khả năng chọn "phương pháp"
- 5.6% khả năng chọn "điều trị"
```

---

##### **Ví Dụ So Sánh Với Các Giá Trị Top-P Khác:**

**Với top_p = 0.5 (50%):**
```
Từ                | Xác suất | Tích lũy | Trong nucleus?
-------------------|----------|----------|---------------
"triệu chứng"     | 35%      | 35%      | ✅ (35% ≤ 50%)
"nguyên nhân"     | 25%      | 60%      | ❌ (60% > 50%) - Dừng!

Nucleus: {"triệu chứng"}
→ Rất restrictive, chỉ chọn từ có xác suất cao nhất
```

**Với top_p = 0.95 (95%):**
```
Từ                | Xác suất | Tích lũy | Trong nucleus?
-------------------|----------|----------|---------------
"triệu chứng"     | 35%      | 35%      | ✅
"nguyên nhân"     | 25%      | 60%      | ✅
"biến chứng"      | 15%      | 75%      | ✅
"phương pháp"     | 10%      | 85%      | ✅
"điều trị"        | 5%       | 90%      | ✅
"phòng ngừa"      | 3%       | 93%      | ✅
"lịch sử"         | 2%       | 95%      | ✅ (95% ≤ 95%) ✅ Dừng!
"nghiên cứu"      | 1%       | 96%      | ❌ (96% > 95%) - Bỏ qua

Nucleus: {"triệu chứng", "nguyên nhân", "biến chứng", "phương pháp", 
          "điều trị", "phòng ngừa", "lịch sử"}
→ Đa dạng hơn, bao gồm cả từ có xác suất thấp
```

**Với top_p = 1.0 (100%):**
```
Nucleus = Toàn bộ vocabulary (50,000 từ)
→ Không filter gì cả, chọn từ bất kỳ
→ Dễ hallucinate, không khuyến nghị
```

---

##### **Tại Sao Dùng Cumulative Probability Thay Vì Chỉ Lấy Top-K?**

**Top-K (chỉ lấy K từ có xác suất cao nhất):**
```
top_k = 5
→ Luôn lấy 5 từ đầu tiên, bất kể xác suất của chúng
→ Ví dụ: Nếu 5 từ đầu chỉ có tổng 30% xác suất → Vẫn chỉ chọn 5 từ đó
```

**Top-P (Nucleus Sampling):**
```
top_p = 0.9
→ Lấy các từ cho đến khi tích lũy đạt 90%
→ Linh hoạt hơn: Có thể lấy 3 từ (nếu chúng đã đạt 90%) hoặc 10 từ (nếu cần)
→ Đảm bảo luôn cover 90% khả năng
```

**Ví dụ minh họa sự khác biệt:**

**Scenario: Xác suất tập trung cao**
```
"triệu chứng"     → 60%
"nguyên nhân"     → 30%
"biến chứng"      → 5%
... (các từ khác) → 5%

Với top_k = 5:
→ Lấy 5 từ đầu (dù chỉ cần 2 từ đã đạt 90%)

Với top_p = 0.9:
→ Chỉ lấy 2 từ đầu (vì đã đạt 90%) ✅ Linh hoạt hơn
```

**Scenario: Xác suất phân tán**
```
"triệu chứng"     → 20%
"nguyên nhân"     → 15%
"biến chứng"      → 12%
"phương pháp"     → 10%
"điều trị"        → 8%
"phòng ngừa"      → 7%
"lịch sử"         → 6%
... (nhiều từ khác với xác suất thấp)

Với top_k = 5:
→ Chỉ lấy 5 từ đầu (tổng = 65%) → Thiếu 25%

Với top_p = 0.9:
→ Lấy đến khi đạt 90% (có thể cần 10-15 từ) ✅ Đầy đủ hơn
```

---

##### **Tóm Tắt: Top-P Hoạt Động Như Thế Nào?**

1. **LLM tính xác suất:** Neural network → Logits → Softmax → Probabilities
2. **Sắp xếp giảm dần:** Từ có xác suất cao nhất → thấp nhất
3. **Tính tích lũy:** Cumulative = Tổng xác suất từ đầu đến từ hiện tại
4. **Tìm nucleus:** Lấy các từ cho đến khi tích lũy ≤ top_p
5. **Renormalize:** Chia lại xác suất trong nucleus để tổng = 100%
6. **Sample:** Chọn ngẫu nhiên từ nucleus theo xác suất đã renormalize

**Lợi ích của Top-P:**
- ✅ Linh hoạt: Tự động điều chỉnh số lượng từ dựa trên phân phối xác suất
- ✅ Đảm bảo coverage: Luôn cover P% khả năng
- ✅ Cân bằng: Vừa đa dạng vừa không quá random

**Với top_p = 0.5 (50%):**
```
Tích lũy:
"triệu chứng"     → 35% (tích lũy: 35%)
"nguyên nhân"     → 25% (tích lũy: 60%) ✅ Đạt 50%

→ Chỉ chọn từ: {"triệu chứng", "nguyên nhân"}
→ Rất restrictive, chỉ chọn từ có xác suất cao nhất
```

**Với top_p = 0.95 (95%):**
```
Tích lũy:
"triệu chứng"     → 35%
"nguyên nhân"     → 25%
"biến chứng"      → 15%
"phương pháp"     → 10%
"điều trị"        → 5%
"phòng ngừa"      → 3%
"lịch sử"         → 2%  (tích lũy: 95%) ✅ Đạt 95%

→ Chọn từ trong tập lớn hơn, bao gồm cả các từ ít phổ biến hơn
→ Đa dạng hơn, nhưng có thể chọn từ không phù hợp
```

#### **Ví Dụ Minh Họa Top-P với Các Giá Trị Khác Nhau:**

**Prompt:** "Triệu chứng của bệnh tiểu đường là"

**Với top_p = 0.5 (Restrictive):**
```
Output: "Triệu chứng của bệnh tiểu đường là khát nước, đi tiểu nhiều, 
        mệt mỏi và sụt cân."
```
- ✅ **Ưu điểm:** Chính xác, predictable, ít lỗi
- ❌ **Nhược điểm:** Có thể lặp lại, thiếu đa dạng

**Với top_p = 0.9 (Hiện tại - Cân bằng):**
```
Output: "Triệu chứng của bệnh tiểu đường là khát nước, đi tiểu nhiều, 
        mệt mỏi, sụt cân không rõ nguyên nhân, và nhìn mờ."
```
- ✅ **Ưu điểm:** Cân bằng giữa chính xác và đa dạng
- ✅ **Khuyến nghị:** Phù hợp cho RAG y tế

**Với top_p = 0.95 (Rất đa dạng):**
```
Output: "Triệu chứng của bệnh tiểu đường là khát nước, đi tiểu nhiều, 
        mệt mỏi, sụt cân, nhìn mờ, và một số bệnh nhân có thể gặp 
        các biểu hiện khác như ngứa da hoặc vết thương lâu lành."
```
- ✅ **Ưu điểm:** Đa dạng, có thể cover nhiều khía cạnh
- ⚠️ **Nhược điểm:** Có thể thêm thông tin không chắc chắn

**Với top_p = 1.0 (Không filter):**
```
Output: "Triệu chứng của bệnh tiểu đường là khát nước, đi tiểu nhiều, 
        mệt mỏi, sụt cân, và một số triệu chứng khác như đau đầu, 
        chóng mặt, buồn nôn..." (có thể có thông tin không chính xác)
```
- ❌ **Nhược điểm:** Quá đa dạng, có thể hallucinate
- ❌ **Không khuyến nghị:** Đặc biệt cho domain y tế

#### **Bảng So Sánh Top-P:**

| Top-P | Tập Từ Chọn | Đặc Điểm | Khi Nào Dùng |
|-------|-------------|----------|--------------|
| **0.1-0.5** | Rất nhỏ (chỉ từ có xác suất cao) | Rất restrictive, predictable | Cần độ chính xác cao, factual content |
| **0.7-0.9** | Vừa phải | ✅ **Cân bằng tốt** | ✅ **Khuyến nghị cho RAG** |
| **0.9-0.95** | Lớn (bao gồm cả từ ít phổ biến) | Đa dạng, creative | Creative writing, brainstorming |
| **0.95-1.0** | Rất lớn (gần như tất cả) | Quá đa dạng, dễ hallucinate | ❌ Không khuyến nghị cho y tế |

#### **Top-P vs Temperature:**

**Temperature** và **Top-P** đều ảnh hưởng đến độ đa dạng, nhưng khác nhau:

| Parameter | Ảnh Hưởng | Cách Hoạt Động |
|-----------|-----------|----------------|
| **Temperature** | Làm phẳng/phóng đại xác suất | Nhân tất cả xác suất với temperature |
| **Top-P** | Giới hạn tập từ được chọn | Chỉ chọn từ có tích lũy ≤ P |

**Ví dụ:**
```
Temperature = 0.2 (thấp):
→ Làm phẳng xác suất → Từ có xác suất cao càng cao hơn
→ Predictable hơn

Top-P = 0.9:
→ Chỉ chọn từ trong top 90% tích lũy
→ Vẫn giữ được đa dạng trong tập đó
```

**Kết hợp trong project:**
- `temperature = 0.2` (thấp) → Chính xác
- `top_p = 0.9` (vừa) → Đa dạng vừa phải
- ✅ **Kết hợp tốt:** Vừa chính xác vừa tự nhiên

---

#### **Tóm Tắt: Top-K vs Top-P**

| Parameter | Vị Trí | Mục Đích | Giá Trị Hiện Tại | Ảnh Hưởng |
|-----------|--------|----------|------------------|------------|
| **Top-K (Retrieval)** | `retriever.py` | Số chunks lấy về từ DB | `5` | Số lượng context gửi cho LLM |
| **Top-P (Generation)** | `ollama_llm.py` | Nucleus sampling khi generate | `0.9` | Độ đa dạng của câu trả lời |

**Lưu ý:** 
- Top-K trong retrieval ≠ Top-K trong LLM sampling (không dùng trong project này)
- Top-P chỉ dùng trong LLM generation, không liên quan đến retrieval

---

### 🔹 **Noise và Context: Hiểu Đúng Trong RAG**

Hai khái niệm quan trọng khi đánh giá hiệu quả RAG là **Noise** (nhiễu) và **Context** (ngữ cảnh). Hiểu rõ chúng giúp tối ưu hệ thống tốt hơn.

---

#### **1. Context (Ngữ Cảnh) Là Gì?**

**Context** là thông tin liên quan được cung cấp cho LLM để trả lời câu hỏi. Trong RAG, context thường là các chunks (đoạn tài liệu) được retrieve từ vector database.

**Ví dụ cụ thể:**

**Câu hỏi:** "Triệu chứng của bệnh tiểu đường là gì?"

**Context tốt (Relevant Context):**
```
Chunk 1: "Triệu chứng của bệnh tiểu đường bao gồm khát nước, đi tiểu nhiều, 
         mệt mỏi, sụt cân không rõ nguyên nhân, và nhìn mờ."

Chunk 2: "Các dấu hiệu ban đầu của bệnh tiểu đường thường là khát nước 
         quá mức và đi tiểu thường xuyên, đặc biệt vào ban đêm."
```
✅ **Đánh giá:** Context này **rất liên quan** → LLM có thể trả lời chính xác

**Context đầy đủ (Complete Context):**
```
Chunk 1: "Triệu chứng của bệnh tiểu đường bao gồm khát nước, đi tiểu nhiều..."
Chunk 2: "Các dấu hiệu ban đầu của bệnh tiểu đường thường là..."
Chunk 3: "Bệnh nhân tiểu đường type 1 thường có triệu chứng đột ngột..."
Chunk 4: "Bệnh nhân tiểu đường type 2 có thể không có triệu chứng rõ ràng..."
```
✅ **Đánh giá:** Context **đầy đủ**, cover nhiều khía cạnh → Trả lời toàn diện

**Context thiếu (Insufficient Context):**
```
Chunk 1: "Triệu chứng của bệnh tiểu đường bao gồm khát nước..."
```
⚠️ **Đánh giá:** Context **quá ít** → LLM có thể thiếu thông tin, trả lời không đầy đủ

---

#### **2. Noise (Nhiễu) Là Gì?**

**Noise** là thông tin **không liên quan** hoặc **ít liên quan** đến câu hỏi, nhưng vẫn được đưa vào context. Noise làm giảm chất lượng câu trả lời vì:
- Làm LLM bị phân tâm
- Tốn token không cần thiết
- Có thể khiến LLM trả lời sai hoặc không chính xác

**Ví dụ cụ thể:**

**Câu hỏi:** "Triệu chứng của bệnh tiểu đường là gì?"

**Context có Noise:**
```
Chunk 1: "Triệu chứng của bệnh tiểu đường bao gồm khát nước..." ✅ Relevant
Chunk 2: "Các dấu hiệu ban đầu của bệnh tiểu đường..." ✅ Relevant
Chunk 3: "Điều trị bệnh tiểu đường bằng thuốc metformin..." ❌ NOISE (về điều trị, không phải triệu chứng)
Chunk 4: "Chế độ ăn uống cho bệnh nhân tiểu đường..." ❌ NOISE (về ăn uống, không phải triệu chứng)
Chunk 5: "Lịch sử nghiên cứu về bệnh tiểu đường từ năm 1920..." ❌ NOISE (về lịch sử, không liên quan)
```
⚠️ **Đánh giá:** 
- 2 chunks liên quan (40%)
- 3 chunks noise (60%)
- **Tỷ lệ noise cao** → LLM có thể bị confuse, trả lời không chính xác

**Context ít Noise:**
```
Chunk 1: "Triệu chứng của bệnh tiểu đường bao gồm khát nước..." ✅
Chunk 2: "Các dấu hiệu ban đầu của bệnh tiểu đường..." ✅
Chunk 3: "Bệnh nhân tiểu đường thường cảm thấy mệt mỏi..." ✅
```
✅ **Đánh giá:** 
- 3 chunks đều liên quan (100%)
- **Không có noise** → LLM trả lời chính xác, tập trung

---

#### **3. Mối Quan Hệ Giữa Context và Noise**

**Context = Relevant Information + Noise**

```
Context Tổng = Context Liên Quan + Context Không Liên Quan (Noise)
                ↓                      ↓
            Giúp LLM trả lời      Làm LLM bị confuse
```

**Mục tiêu:** Tối đa hóa Context Liên Quan, tối thiểu hóa Noise

**Ví dụ minh họa:**

**Scenario 1: Context tốt, ít noise**
```
Câu hỏi: "Triệu chứng là gì?"

Context:
- Chunk 1: Về triệu chứng ✅
- Chunk 2: Về triệu chứng ✅
- Chunk 3: Về triệu chứng ✅

Noise: 0%
Relevance: 100%

→ LLM trả lời: "Triệu chứng của bệnh tiểu đường bao gồm khát nước, 
                đi tiểu nhiều, mệt mỏi, sụt cân..." ✅ Chính xác
```

**Scenario 2: Context vừa, có noise**
```
Câu hỏi: "Triệu chứng là gì?"

Context:
- Chunk 1: Về triệu chứng ✅
- Chunk 2: Về triệu chứng ✅
- Chunk 3: Về điều trị ❌ (noise)
- Chunk 4: Về phòng ngừa ❌ (noise)

Noise: 50%
Relevance: 50%

→ LLM trả lời: "Triệu chứng của bệnh tiểu đường bao gồm khát nước, 
                đi tiểu nhiều. Ngoài ra, điều trị bằng thuốc metformin 
                và phòng ngừa bằng tập thể dục..." ⚠️ Trả lời đúng nhưng 
                có thêm thông tin không liên quan
```

**Scenario 3: Context nhiều noise**
```
Câu hỏi: "Triệu chứng là gì?"

Context:
- Chunk 1: Về triệu chứng ✅
- Chunk 2: Về điều trị ❌
- Chunk 3: Về phòng ngừa ❌
- Chunk 4: Về lịch sử ❌
- Chunk 5: Về nghiên cứu ❌

Noise: 80%
Relevance: 20%

→ LLM trả lời: "Triệu chứng của bệnh tiểu đường... Ngoài ra, bệnh này 
                được nghiên cứu từ năm 1920, điều trị bằng thuốc, và 
                phòng ngừa bằng..." ❌ Trả lời lẫn lộn, không tập trung
```

---

#### **4. Cách Đánh Giá Hiệu Quả RAG Dựa Trên Noise và Context**

##### **A. Đánh Giá Context Quality (Chất Lượng Ngữ Cảnh)**

**Metrics:**

1. **Relevance Score (Độ Liên Quan):**
   ```
   Relevance = (Số chunks liên quan) / (Tổng số chunks) × 100%
   
   Ví dụ:
   - 5 chunks, 4 liên quan → Relevance = 80% ✅
   - 5 chunks, 2 liên quan → Relevance = 40% ⚠️
   - 5 chunks, 5 liên quan → Relevance = 100% ✅✅
   ```

2. **Coverage (Độ Bao Phủ):**
   ```
   Coverage = Số khía cạnh được cover / Tổng khía cạnh cần thiết
   
   Ví dụ câu hỏi: "Triệu chứng và nguyên nhân là gì?"
   - Context có: Triệu chứng ✅, Nguyên nhân ✅ → Coverage = 100% ✅
   - Context có: Triệu chứng ✅, Nguyên nhân ❌ → Coverage = 50% ⚠️
   ```

3. **Completeness (Độ Đầy Đủ):**
   ```
   Completeness = Độ chi tiết của context / Độ chi tiết cần thiết
   
   Ví dụ:
   - Câu hỏi: "Triệu chứng là gì?"
   - Context: "Triệu chứng: khát nước, đi tiểu nhiều" → Đủ ✅
   - Context: "Triệu chứng: khát nước" → Thiếu ⚠️
   ```

##### **B. Đánh Giá Noise Level (Mức Độ Nhiễu)**

**Metrics:**

1. **Noise Ratio (Tỷ Lệ Nhiễu):**
   ```
   Noise Ratio = (Số chunks không liên quan) / (Tổng số chunks) × 100%
   
   Ví dụ:
   - 5 chunks, 1 noise → Noise Ratio = 20% ✅ (Chấp nhận được)
   - 5 chunks, 2 noise → Noise Ratio = 40% ⚠️ (Nhiều)
   - 5 chunks, 3 noise → Noise Ratio = 60% ❌ (Quá nhiều)
   ```

2. **Signal-to-Noise Ratio (SNR):**
   ```
   SNR = Relevance / Noise Ratio
   
   Ví dụ:
   - Relevance = 80%, Noise = 20% → SNR = 4.0 ✅ (Tốt)
   - Relevance = 60%, Noise = 40% → SNR = 1.5 ⚠️ (Vừa)
   - Relevance = 40%, Noise = 60% → SNR = 0.67 ❌ (Kém)
   ```

##### **C. Đánh Giá Tổng Thể**

**Bảng Đánh Giá:**

| Metric | Tốt ✅ | Vừa ⚠️ | Kém ❌ |
|--------|--------|--------|--------|
| **Relevance** | ≥ 80% | 50-80% | < 50% |
| **Noise Ratio** | ≤ 20% | 20-40% | > 40% |
| **SNR** | ≥ 4.0 | 1.5-4.0 | < 1.5 |
| **Coverage** | 100% | 50-99% | < 50% |

**Ví dụ Đánh Giá:**

**Case 1: RAG Tốt**
```
Câu hỏi: "Triệu chứng là gì?"

Retrieved chunks:
- Chunk 1: Về triệu chứng (score: 0.92) ✅
- Chunk 2: Về triệu chứng (score: 0.88) ✅
- Chunk 3: Về triệu chứng (score: 0.85) ✅

Đánh giá:
- Relevance: 100% ✅
- Noise Ratio: 0% ✅
- SNR: ∞ (không có noise) ✅
- Coverage: 100% ✅

→ RAG hiệu quả cao ✅
```

**Case 2: RAG Vừa**
```
Câu hỏi: "Triệu chứng là gì?"

Retrieved chunks:
- Chunk 1: Về triệu chứng (score: 0.92) ✅
- Chunk 2: Về triệu chứng (score: 0.88) ✅
- Chunk 3: Về điều trị (score: 0.65) ❌
- Chunk 4: Về phòng ngừa (score: 0.62) ❌

Đánh giá:
- Relevance: 50% ⚠️
- Noise Ratio: 50% ⚠️
- SNR: 1.0 ⚠️
- Coverage: 100% ✅

→ RAG hiệu quả vừa ⚠️ (Cần cải thiện retrieval)
```

**Case 3: RAG Kém**
```
Câu hỏi: "Triệu chứng là gì?"

Retrieved chunks:
- Chunk 1: Về triệu chứng (score: 0.92) ✅
- Chunk 2: Về điều trị (score: 0.65) ❌
- Chunk 3: Về phòng ngừa (score: 0.62) ❌
- Chunk 4: Về lịch sử (score: 0.45) ❌
- Chunk 5: Về nghiên cứu (score: 0.40) ❌

Đánh giá:
- Relevance: 20% ❌
- Noise Ratio: 80% ❌
- SNR: 0.25 ❌
- Coverage: 100% ✅

→ RAG hiệu quả kém ❌ (Cần cải thiện embedding/retrieval)
```

---

#### **5. Các Yếu Tố Ảnh Hưởng Đến Noise và Context**

##### **A. Yếu Tố Tăng Noise:**

1. **Top-K quá lớn:**
   ```
   top_k = 10 → Lấy nhiều chunks → Tăng khả năng có noise
   ```

2. **Embedding model kém:**
   ```
   Model nhỏ/kém → Similarity search không chính xác → Retrieve nhầm chunks
   ```

3. **Chunking không tốt:**
   ```
   Chunk quá lớn → Mỗi chunk chứa nhiều thông tin → Có thể có phần không liên quan
   ```

4. **Không có score threshold:**
   ```
   Lấy tất cả chunks (kể cả score thấp) → Nhiều noise
   ```

##### **B. Yếu Tố Tăng Context Quality:**

1. **Top-K phù hợp:**
   ```
   top_k = 5-7 → Cân bằng giữa đầy đủ và ít noise
   ```

2. **Embedding model tốt:**
   ```
   Model lớn/chất lượng cao → Similarity search chính xác → Retrieve đúng chunks
   ```

3. **Chunking tốt:**
   ```
   Chunk size phù hợp → Mỗi chunk tập trung vào 1 chủ đề → Context rõ ràng
   ```

4. **Có score threshold:**
   ```
   Chỉ lấy chunks có score ≥ 0.7 → Loại bỏ noise
   ```

5. **Reranking:**
   ```
   Dùng model rerank để sắp xếp lại → Tăng relevance
   ```

---

#### **6. Cách Giảm Noise và Tăng Context Quality**

##### **A. Tối Ưu Retrieval:**

```python
# 1. Thêm score threshold
def retrieve_chunks(question: str, top_k: int = 5, min_score: float = 0.7):
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        score_threshold=min_score  # ← Chỉ lấy chunks có score cao
    )
    return response.points

# 2. Dynamic top_k dựa trên score
def retrieve_chunks_dynamic(question: str, min_score: float = 0.7):
    # Lấy nhiều chunks, sau đó filter
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=20  # Lấy nhiều
    )
    # Chỉ giữ chunks có score >= min_score
    filtered = [p for p in response.points if p.score >= min_score]
    return filtered[:5]  # Giới hạn tối đa 5
```

##### **B. Cải Thiện Chunking:**

```python
# Chunk nhỏ hơn, tập trung hơn
chunk_size = 400  # Giảm từ 500
chunk_overlap = 80  # Giảm từ 100

# Hoặc dùng semantic chunking (chia theo ý nghĩa, không phải ký tự)
from langchain.text_splitter import SemanticChunker
splitter = SemanticChunker.from_tiktoken_encoder(
    text_splitter=RecursiveCharacterTextSplitter(),
    chunk_size=500
)
```

##### **C. Dùng Reranking:**

```python
# Sau khi retrieve, rerank lại để tăng relevance
from sentence_transformers import CrossEncoder

reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

def rerank_chunks(question: str, chunks: list):
    pairs = [[question, chunk.text] for chunk in chunks]
    scores = reranker.predict(pairs)
    
    # Sắp xếp lại theo score mới
    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    return [chunk for chunk, score in ranked[:5]]
```

##### **D. Hybrid Search:**

```python
# Kết hợp vector search + keyword search
def hybrid_search(question: str, top_k: int = 5):
    # 1. Vector search
    vector_results = vector_search(question, top_k=10)
    
    # 2. Keyword search (BM25)
    keyword_results = keyword_search(question, top_k=10)
    
    # 3. Combine và rerank
    combined = combine_results(vector_results, keyword_results)
    return rerank(combined)[:top_k]
```

---

#### **7. Ví Dụ Thực Tế: So Sánh RAG Có/Không Noise**

**Câu hỏi:** "Tôi muốn biết về triệu chứng và cách phòng ngừa bệnh tiểu đường"

**RAG với ít noise (Good):**
```
Context:
1. "Triệu chứng của bệnh tiểu đường bao gồm..." ✅
2. "Các dấu hiệu ban đầu thường là..." ✅
3. "Phòng ngừa bệnh tiểu đường bằng cách..." ✅
4. "Chế độ ăn uống và tập thể dục giúp phòng ngừa..." ✅

Noise: 0%
Relevance: 100%

LLM Answer: "Triệu chứng của bệnh tiểu đường bao gồm khát nước, đi tiểu nhiều, 
            mệt mỏi, sụt cân. Để phòng ngừa, bạn nên có chế độ ăn uống lành mạnh, 
            tập thể dục thường xuyên..." ✅ Chính xác, đầy đủ
```

**RAG với nhiều noise (Bad):**
```
Context:
1. "Triệu chứng của bệnh tiểu đường bao gồm..." ✅
2. "Điều trị bằng thuốc metformin..." ❌ (noise - về điều trị)
3. "Lịch sử nghiên cứu từ năm 1920..." ❌ (noise - về lịch sử)
4. "Phòng ngừa bệnh tiểu đường bằng cách..." ✅
5. "Các biến chứng của bệnh tiểu đường..." ❌ (noise - về biến chứng)

Noise: 60%
Relevance: 40%

LLM Answer: "Triệu chứng của bệnh tiểu đường bao gồm khát nước, đi tiểu nhiều. 
            Bệnh này được nghiên cứu từ năm 1920, điều trị bằng thuốc metformin, 
            và có nhiều biến chứng. Để phòng ngừa..." ⚠️ Trả lời đúng nhưng 
            có thông tin thừa, không tập trung
```

---

#### **8. Tóm Tắt: Noise vs Context**

| Khái Niệm | Định Nghĩa | Ảnh Hưởng | Mục Tiêu |
|-----------|------------|-----------|----------|
| **Context** | Thông tin được cung cấp cho LLM | Càng liên quan càng tốt | Tối đa hóa relevance |
| **Noise** | Thông tin không liên quan trong context | Làm giảm chất lượng | Tối thiểu hóa noise |
| **Relevance** | Độ liên quan của context | Quyết định chất lượng answer | ≥ 80% |
| **SNR** | Tỷ lệ signal/noise | Đo hiệu quả RAG | ≥ 4.0 |

**Công thức đánh giá:**
```
RAG Quality = f(Relevance, Noise Ratio, Coverage, Completeness)

Mục tiêu:
- Relevance ↑
- Noise Ratio ↓
- Coverage = 100%
- Completeness = 100%
```

---

## 📁 Cấu Trúc File và Chức Năng

### 🔹 **Core Files**

#### `app/api.py`
**Chức năng:** FastAPI endpoint chính cho chatbot
- **Input:** Câu hỏi từ người dùng (`/chat` endpoint)
- **Flow:**
  1. Guardrail kiểm tra câu hỏi
  2. Retrieval tìm kiếm tài liệu liên quan
  3. Format context và sources
  4. Build prompt với context
  5. Generate answer bằng LLM
  6. Trả về answer kèm sources
- **Output:** JSON với `question`, `answer`, `sources`

#### `app/ingest.py`
**Chức năng:** Pipeline nạp tài liệu PDF vào vector database
- **Flow:**
  1. Load PDF từ file system
  2. Chunking tài liệu thành các đoạn nhỏ
  3. Embedding mỗi chunk thành vector
  4. Lưu vào Qdrant với metadata (page, source)
- **Sử dụng:** Chạy một lần để index tài liệu

---

### 🔹 **Utils - PDF Processing**

#### `app/utils/pdf_loader.py`
**Chức năng:** Load và parse file PDF
- **Công nghệ:** LangChain `PyPDFLoader`
- **Input:** Đường dẫn file PDF
- **Output:** List `Document` objects với `page_content` và `metadata`
- **Có thể thay bằng API:** ✅
  - Unstructured API
  - Google Document AI
  - AWS Textract
  - Azure Form Recognizer

#### `app/utils/chunker.py`
**Chức năng:** Chia nhỏ tài liệu thành chunks
- **Công nghệ:** LangChain `RecursiveCharacterTextSplitter`
- **Tham số:**
  - `chunk_size`: 500 ký tự
  - `chunk_overlap`: 100 ký tự
- **Xử lý:** Clean text (remove newlines, normalize spaces)
- **Có thể thay bằng API:** ⚠️ (Thường xử lý local vì đơn giản, nhưng có thể dùng API nếu cần logic phức tạp)

---

### 🔹 **Utils - Embedding**

#### `app/utils/embedder.py`
**Chức năng:** Tạo embeddings từ text
- **Model:** `BAAI/bge-small-en-v1.5` (HuggingFace)
- **Device:** 
  - `cuda` cho ingest (batch processing)
  - `cpu` cho retrieval (real-time)
- **Có thể thay bằng API:** ✅ **KHUYẾN NGHỊ**
  - OpenAI Embeddings API (`text-embedding-3-small`, `text-embedding-3-large`)
  - HuggingFace Inference API
  - Cohere Embed API
  - Google Vertex AI Embeddings
  - **Lợi ích:** 
    - Không cần GPU
    - Không cần download model
    - Dễ scale
    - Tự động update model

---

### 🔹 **Utils - Retrieval**

#### `app/utils/retriever.py`
**Chức năng:** Tìm kiếm tài liệu liên quan từ vector database
- **Flow:**
  1. Embed câu hỏi thành vector
  2. Query Qdrant với similarity search
  3. Trả về top-k chunks có score cao nhất
- **Công nghệ:** Qdrant Client (đã là API/service)
- **Có thể thay bằng API:** ✅ (Đã dùng Qdrant service, có thể thay bằng)
  - Pinecone API
  - Weaviate Cloud
  - Milvus Cloud
  - Zilliz Cloud

#### `app/utils/context_formatter.py`
**Chức năng:** Format kết quả retrieval thành context và sources
- **Input:** Qdrant query results
- **Output:** 
  - `contexts`: List text chunks
  - `sources`: List metadata (page, source)
- **Có thể thay bằng API:** ❌ (Logic đơn giản, xử lý local)

---

### 🔹 **Utils - Prompt & Guardrail**

#### `app/utils/prompt.py`
**Chức năng:** Xây dựng prompt cho LLM
- **Template:** 
  - System role: "Trợ lý y tế"
  - Instruction: Chỉ dùng thông tin trong tài liệu
  - Context: Các chunks liên quan
  - Question: Câu hỏi người dùng
- **Có thể thay bằng API:** ❌ (Logic business, xử lý local)

#### `app/utils/guardrail.py`
**Chức năng:** Kiểm tra và filter câu hỏi không phù hợp
- **Logic:** Tìm keywords cấm (chẩn đoán, điều trị, thuốc...)
- **Output:** Warning message nếu phát hiện
- **Có thể thay bằng API:** ✅ (Có thể dùng LLM để phân tích tốt hơn)
  - OpenAI Moderation API
  - Custom classification API
  - LLM-based guardrail service

---

### 🔹 **LLM**

#### `app/llm/ollama_llm.py`
**Chức năng:** Generate answer từ prompt
- **Model:** `qwen2.5:7b` (chạy local qua Ollama)
- **Features:**
  - Auto-wait cho Ollama service
  - Auto-pull model nếu chưa có
  - Temperature: 0.2, Top-p: 0.9
- **Có thể thay bằng API:** ✅ **ĐÃ DÙNG API** (Ollama API)
  - **Các lựa chọn khác:**
    - OpenAI GPT-4/GPT-3.5 API
    - Anthropic Claude API
    - Google Gemini API
    - Azure OpenAI Service
    - HuggingFace Inference API

---

## 🔄 Phân Tích: Local vs API

### ✅ **Nên Thay Bằng API**

| Component | Hiện Tại | API Thay Thế | Lợi Ích |
|-----------|----------|--------------|---------|
| **Embedding** | Local HuggingFace model | OpenAI Embeddings API | Không cần GPU, dễ scale, model tốt hơn |
| **LLM** | Ollama local | OpenAI/Claude API | Model tốt hơn, không cần GPU, ổn định hơn |
| **PDF Loader** | Local PyPDF | Unstructured API | Xử lý tốt hơn, support nhiều format |
| **Vector DB** | Qdrant self-hosted | Pinecone/Weaviate Cloud | Managed service, không cần maintain |

### ⚠️ **Có Thể Thay Nhưng Không Cần Thiết**

| Component | Lý Do |
|-----------|-------|
| **Chunker** | Logic đơn giản, xử lý local nhanh |
| **Context Formatter** | Transform đơn giản, không cần API |
| **Prompt Builder** | Business logic, nên giữ local |

### ❌ **Nên Giữ Local**

| Component | Lý Do |
|-----------|-------|
| **API Endpoint** | Core service, phải chạy local |
| **Retrieval Logic** | Orchestration logic |
| **Guardrail** | Có thể dùng API nhưng logic đơn giản nên giữ local |

---

## 🚀 Đề Xuất Kiến Trúc Hybrid

### **Kiến Trúc Hiện Tại (Local-Heavy)**
```
PDF → Local Chunking → Local Embedding → Qdrant → Local Retrieval → Ollama Local → Answer
```

### **Kiến Trúc Tối Ưu (API-Heavy)**
```
PDF → API (Unstructured) → Local Chunking → API Embedding (OpenAI) → Pinecone → Local Retrieval → API LLM (OpenAI) → Answer
```

### **Lợi Ích Khi Chuyển Sang API:**
1. **Giảm chi phí infrastructure:**
   - Không cần GPU server
   - Không cần maintain Ollama/Qdrant
   - Pay-per-use pricing

2. **Tăng chất lượng:**
   - OpenAI embeddings tốt hơn
   - GPT-4 tốt hơn qwen2.5
   - Managed services ổn định hơn

3. **Dễ scale:**
   - Auto-scaling với cloud APIs
   - Không lo về resource limits

4. **Giảm complexity:**
   - Ít services cần maintain
   - Ít dependencies

### **Nhược Điểm:**
1. **Chi phí:** Pay-per-use có thể đắt với traffic cao
2. **Latency:** Network calls có thể chậm hơn local
3. **Privacy:** Data gửi lên third-party services
4. **Dependency:** Phụ thuộc vào external services

---

## 📊 So Sánh Chi Phí (Ước Tính)

### **Local Setup:**
- GPU Server: $500-1000/tháng
- Storage: $50/tháng
- Maintenance: ~20 giờ/tháng

### **API Setup (1000 queries/tháng):**
- OpenAI Embeddings: ~$0.10/tháng
- OpenAI GPT-4: ~$30-50/tháng
- Pinecone: ~$70/tháng (starter)
- **Total:** ~$100-120/tháng

**Kết luận:** API rẻ hơn với traffic thấp-trung bình, nhưng đắt hơn với traffic rất cao.

---

## 🔧 Migration Path

### **Phase 1: Embedding API** (Dễ nhất)
```python
# Thay embedder.py
from openai import OpenAI
client = OpenAI(api_key="...")

def get_embeddings(device="cpu"):
    # Không cần device nữa
    return client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
```

### **Phase 2: LLM API** (Quan trọng nhất)
```python
# Thay ollama_llm.py
from openai import OpenAI
client = OpenAI(api_key="...")

def generate_answer(prompt: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content
```

### **Phase 3: Vector DB Cloud** (Tùy chọn)
- Migrate từ Qdrant sang Pinecone
- Export vectors từ Qdrant
- Import vào Pinecone

---

## 📝 Kết Luận

### **Nên Thay Ngay:**
1. ✅ **Embedding → OpenAI API** (Dễ, rẻ, tốt hơn)
2. ✅ **LLM → OpenAI/Claude API** (Chất lượng tốt hơn nhiều)

### **Có Thể Thay Sau:**
3. ⚠️ **PDF Loader → Unstructured API** (Nếu cần xử lý tốt hơn)
4. ⚠️ **Vector DB → Pinecone** (Nếu muốn managed service)

### **Giữ Local:**
- API endpoint (FastAPI)
- Retrieval orchestration
- Prompt building
- Context formatting

---

## 🎯 Các Thông Số Ảnh Hưởng Đến Chất Lượng Câu Trả Lời (Local Setup)

Khi sử dụng setup local hiện tại, các thông số sau đây ảnh hưởng trực tiếp đến chất lượng câu trả lời của RAG system:

### 1️⃣ **Chunking Parameters** (`app/utils/chunker.py`)

#### **`chunk_size: 500`**
- **Ảnh hưởng:** Độ dài của mỗi chunk (tính bằng ký tự)
- **Tác động:**
  - ✅ **Nhỏ (200-300):** 
    - Ưu: Context chính xác hơn, ít noise
    - Nhược: Có thể mất ngữ cảnh, cần nhiều chunks hơn
  - ✅ **Vừa (500-800):** 
    - Cân bằng tốt giữa ngữ cảnh và độ chính xác
    - **Hiện tại: 500** - Phù hợp cho tài liệu y tế
  - ❌ **Lớn (1000+):** 
    - Ưu: Giữ được ngữ cảnh đầy đủ
    - Nhược: Nhiều noise, retrieval kém chính xác, tốn token LLM
- **Khuyến nghị:** 
  - Tài liệu y tế: **400-600** ký tự
  - Tài liệu kỹ thuật: **600-800** ký tự
  - Tài liệu đơn giản: **300-500** ký tự

#### **`chunk_overlap: 100`**
- **Ảnh hưởng:** Số ký tự overlap giữa các chunks liên tiếp
- **Tác động:**
  - ✅ **Có overlap (50-150):** 
    - Tránh mất thông tin ở ranh giới chunks
    - Đảm bảo context liên tục
    - **Hiện tại: 100** - Tốt (20% của chunk_size)
  - ❌ **Không overlap (0):** 
    - Có thể cắt đứt câu/đoạn văn
    - Mất thông tin quan trọng ở ranh giới
- **Khuyến nghị:** **15-25% của chunk_size**
  - Với chunk_size=500 → overlap=75-125 ✅

#### **Text Cleaning**
- **Ảnh hưởng:** Normalize text trước khi chunking
- **Tác động:**
  - Loại bỏ newlines thừa
  - Chuẩn hóa spaces
  - Giúp chunking chính xác hơn

---

### 2️⃣ **Embedding Model** (`app/utils/embedder.py`)

#### **Model: `BAAI/bge-small-en-v1.5`**
- **Ảnh hưởng:** Chất lượng vector representation
- **Đặc điểm:**
  - Dimension: 384
  - Model size: ~130MB
  - Tốc độ: Nhanh (small model)
- **Tác động đến chất lượng:**
  - ✅ **Ưu điểm:**
    - Nhanh, nhẹ
    - Phù hợp cho tiếng Anh
    - Tốt cho semantic search
  - ❌ **Nhược điểm:**
    - Kém với tiếng Việt (model train cho English)
    - Chất lượng thấp hơn các model lớn hơn
    - Không tối ưu cho domain-specific (y tế)
- **Khuyến nghị cải thiện:**
  - Dùng model lớn hơn: `BAAI/bge-large-en-v1.5` (1024 dim)
  - Hoặc model đa ngôn ngữ: `BAAI/bge-m3` (multilingual)
  - Hoặc model y tế: `sentence-transformers/all-MiniLM-L6-v2` + fine-tune

#### **`normalize_embeddings: True`**
- **Ảnh hưởng:** Normalize vectors về unit length
- **Tác động:**
  - ✅ Cosine similarity chính xác hơn
  - ✅ Tốc độ tính toán nhanh hơn
  - ✅ **Nên giữ True** - Best practice

#### **`batch_size: 32 (cuda) / 1 (cpu)`**
- **Ảnh hưởng:** Tốc độ xử lý
- **Tác động:**
  - Batch lớn → nhanh hơn nhưng tốn memory
  - **Hiện tại:** Phù hợp cho ingest (batch) và retrieval (single)

---

### 3️⃣ **Retrieval Parameters** (`app/utils/retriever.py`)

#### **`top_k: 5`** (default trong `api.py`)
- **Ảnh hưởng:** Số lượng chunks được retrieve
- **Tác động:**
  - ✅ **Nhỏ (3-5):** 
    - Ưu: Focus vào thông tin liên quan nhất, ít noise
    - Nhược: Có thể thiếu context quan trọng
    - **Hiện tại: 5** - Tốt cho câu hỏi đơn giản
  - ✅ **Vừa (5-10):** 
    - Cân bằng tốt cho hầu hết câu hỏi
    - **Khuyến nghị cho câu hỏi phức tạp**
  - ❌ **Lớn (15+):** 
    - Ưu: Đầy đủ context
    - Nhược: Nhiều noise, tốn token LLM, có thể confuse model
- **Khuyến nghị:**
  - Câu hỏi đơn giản: **3-5 chunks**
  - Câu hỏi phức tạp: **7-10 chunks**
  - Câu hỏi cần tổng hợp nhiều nguồn: **10-15 chunks**

#### **Similarity Metric: Cosine** (trong Qdrant config)
- **Ảnh hưởng:** Cách tính độ tương đồng
- **Tác động:**
  - ✅ **Cosine:** Tốt cho text embeddings (đã normalize)
  - ❌ **Euclidean:** Không phù hợp cho normalized vectors
  - ❌ **Dot Product:** Cần vectors chưa normalize
- **Khuyến nghị:** **Giữ Cosine** - Phù hợp nhất

#### **Score Threshold** (chưa implement)
- **Ảnh hưởng:** Filter chunks có similarity thấp
- **Tác động:**
  - Có thể thêm: `score_threshold: 0.7`
  - Loại bỏ chunks không liên quan
  - **Khuyến nghị:** Implement nếu thấy nhiều irrelevant results

---

### 4️⃣ **LLM Parameters** (`app/llm/ollama_llm.py`)

#### **Model: `qwen2.5:7b`**
- **Ảnh hưởng:** Chất lượng generation
- **Đặc điểm:**
  - Size: 7B parameters
  - Context window: ~32K tokens
  - Multilingual support (tốt với tiếng Việt)
- **Tác động:**
  - ✅ **Ưu điểm:**
    - Tốt với tiếng Việt
    - Miễn phí, chạy local
    - Privacy tốt
  - ❌ **Nhược điểm:**
    - Chất lượng thấp hơn GPT-4/Claude
    - Cần GPU để chạy nhanh
    - Có thể hallucinate nhiều hơn
- **Khuyến nghị cải thiện:**
  - Upgrade lên `qwen2.5:14b` hoặc `qwen2.5:32b` (nếu có GPU)
  - Hoặc dùng `llama3:8b` (tốt hơn cho English)
  - Hoặc chuyển sang API (OpenAI/Claude) cho chất lượng tốt nhất

#### **`temperature: 0.2`**
- **Ảnh hưởng:** Độ "sáng tạo" của model
- **Tác động:**
  - ✅ **Thấp (0.0-0.3):** 
    - Deterministic, factual
    - Phù hợp cho RAG (cần chính xác)
    - **Hiện tại: 0.2** - Tốt ✅
  - ⚠️ **Vừa (0.4-0.7):** 
    - Cân bằng giữa chính xác và tự nhiên
  - ❌ **Cao (0.8-1.0):** 
    - Sáng tạo nhưng dễ hallucinate
    - Không phù hợp cho y tế
- **Khuyến nghị:** **Giữ 0.1-0.3** cho RAG y tế

#### **`top_p: 0.9`**
- **Ảnh hưởng:** Nucleus sampling - giới hạn vocabulary
- **Tác động:**
  - ✅ **0.9-0.95:** 
    - Cân bằng tốt
    - **Hiện tại: 0.9** - Tốt ✅
  - ❌ **Thấp (<0.8):** Quá restrictive
  - ❌ **Cao (>0.95):** Gần như không filter
- **Khuyến nghị:** **Giữ 0.9** hoặc thử 0.85-0.95

#### **`timeout: 180`**
- **Ảnh hưởng:** Thời gian chờ response
- **Tác động:**
  - 180s phù hợp cho model 7B
  - Có thể tăng nếu dùng model lớn hơn

---

### 5️⃣ **Prompt Engineering** (`app/utils/prompt.py`)

#### **System Role: "Trợ lý y tế"**
- **Ảnh hưởng:** Định hướng tone và style của answer
- **Tác động:**
  - ✅ Phù hợp cho domain y tế
  - Có thể cải thiện: Thêm chi tiết về vai trò, giới hạn

#### **Instructions:**
- **"Chỉ sử dụng thông tin trong TÀI LIỆU"**
  - ✅ Quan trọng - Giảm hallucination
  - ✅ **Nên giữ**
- **"Không suy đoán, không dùng kiến thức bên ngoài"**
  - ✅ Tốt - Nhưng có thể quá strict
  - ⚠️ Có thể thêm: "Nếu không có trong tài liệu, hãy nói rõ"
- **"Không tạo nguồn trích dẫn"**
  - ⚠️ Có thể bỏ - Nên có citation để user verify

#### **Context Format:**
- **Format hiện tại:** `"- {context}"` với `\n\n` separator
- **Tác động:**
  - ✅ Dễ đọc
  - ⚠️ Có thể cải thiện: Thêm số thứ tự, source info
- **Khuyến nghị cải thiện:**
```python
context_text = "\n\n".join(
    f"[{i+1}] {c}\n(Nguồn: {source})" 
    for i, (c, source) in enumerate(zip(contexts, sources))
)
```

#### **Prompt Length:**
- **Ảnh hưởng:** Token limit của LLM
- **Tác động:**
  - Với qwen2.5:7b → ~32K tokens
  - Hiện tại: Prompt + 5 chunks (500 chars) ≈ 3000-4000 tokens ✅
  - Có thể tăng top_k lên 10-15 nếu cần

---

### 6️⃣ **Guardrail** (`app/utils/guardrail.py`)

#### **Forbidden Keywords List**
- **Ảnh hưởng:** Filter câu hỏi không phù hợp
- **Keywords hiện tại:**
  - "chẩn đoán", "điều trị", "uống thuốc", "liều lượng", "thay thế bác sĩ"
- **Tác động:**
  - ✅ Bảo vệ khỏi câu hỏi nguy hiểm
  - ⚠️ Có thể quá strict - miss nhiều câu hỏi hợp lệ
- **Khuyến nghị cải thiện:**
  - Dùng LLM-based classification thay vì keyword matching
  - Hoặc dùng regex patterns phức tạp hơn
  - Hoặc dùng OpenAI Moderation API

---

## 📊 Tổng Hợp: Thông Số Quan Trọng Nhất

### **🔴 Rất Quan Trọng (Ảnh hưởng lớn nhất):**
1. **`top_k`** (Retrieval) - Quyết định số lượng context
2. **`chunk_size`** (Chunking) - Quyết định độ dài context
3. **LLM Model** - Quyết định chất lượng generation
4. **Embedding Model** - Quyết định độ chính xác retrieval

### **🟡 Quan Trọng (Ảnh hưởng vừa):**
5. **`temperature`** (LLM) - Ảnh hưởng độ chính xác
6. **`chunk_overlap`** (Chunking) - Ảnh hưởng mất thông tin
7. **Prompt Engineering** - Ảnh hưởng cách model hiểu task

### **🟢 Ít Quan Trọng (Ảnh hưởng nhỏ):**
8. **`top_p`** (LLM) - Fine-tuning
9. **`batch_size`** (Embedding) - Chỉ ảnh hưởng tốc độ
10. **Guardrail keywords** - Chỉ filter, không ảnh hưởng chất lượng answer

---

## 🎯 Khuyến Nghị Tối Ưu Cho Setup Local

### **Cho Chất Lượng Tốt Nhất:**
```python
# Chunking
chunk_size = 600          # Tăng từ 500
chunk_overlap = 120       # Tăng từ 100 (20% của chunk_size)

# Retrieval
top_k = 7                 # Tăng từ 5 cho câu hỏi phức tạp

# LLM
model = "qwen2.5:14b"     # Upgrade từ 7b nếu có GPU
temperature = 0.1         # Giảm từ 0.2 cho chính xác hơn
top_p = 0.9              # Giữ nguyên

# Embedding
model = "BAAI/bge-large-en-v1.5"  # Upgrade từ small
# Hoặc dùng multilingual: "BAAI/bge-m3"
```

### **Cho Tốc Độ Tốt Nhất:**
```python
# Chunking
chunk_size = 400          # Giảm từ 500
chunk_overlap = 80        # Giảm từ 100

# Retrieval
top_k = 3                 # Giảm từ 5

# LLM
model = "qwen2.5:7b"      # Giữ nguyên
temperature = 0.2         # Giữ nguyên
```

### **Cho Cân Bằng:**
```python
# Giữ nguyên các giá trị hiện tại
chunk_size = 500
chunk_overlap = 100
top_k = 5
temperature = 0.2
top_p = 0.9
```

---

## 📚 Tài Liệu Tham Khảo

- [OpenAI Embeddings API](https://platform.openai.com/docs/guides/embeddings)
- [OpenAI Chat Completions API](https://platform.openai.com/docs/guides/text-generation)
- [Pinecone Documentation](https://docs.pinecone.io/)
- [Unstructured API](https://unstructured.io/)
- [LangChain Documentation](https://python.langchain.com/)

---

**Tạo bởi:** AI Assistant  
**Ngày:** 2024  
**Version:** 1.0

