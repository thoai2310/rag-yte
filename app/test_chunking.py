from utils.pdf_loader import load_pdf
from utils.chunker import chunk_documents

PDF_PATH = "/data/pdf/tieuduong.pdf"

docs = load_pdf(PDF_PATH)
chunks = chunk_documents(docs)

print(f"📄 Số trang PDF gốc: {len(docs)}")
print(f"🧩 Số chunk tạo ra: {len(chunks)}")

print("----- CHUNK ĐẦU TIÊN -----")
print(chunks[0].page_content[:500])

print("----- METADATA -----")
print(chunks[0].metadata)
