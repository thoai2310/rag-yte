from utils.pdf_loader import load_pdf

PDF_PATH = "/data/pdf/tieuduong.pdf"

docs = load_pdf(PDF_PATH)

print(f"📄 Số trang PDF: {len(docs)}")
print("----- NỘI DUNG TRANG 1 -----")
print(docs[0].page_content[:1000])
print("----- METADATA -----")
print(docs[0].metadata)
