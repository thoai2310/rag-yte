from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

from utils.pdf_loader import load_pdf
from utils.chunker import chunk_documents
from utils.embedder import get_embeddings


PDF_PATH = "/data/pdf/tieuduong.pdf"
COLLECTION_NAME = "diabetes_docs"


def main():
    # 1️⃣ Load PDF
    documents = load_pdf(PDF_PATH)

    # 2️⃣ Chunking
    chunks = chunk_documents(documents)

    # 3️⃣ Embedding model (local GPU)
    embeddings = get_embeddings()

    # 4️⃣ Kết nối Qdrant
    client = QdrantClient(
        url="http://qdrant:6333"
    )

    # 5️⃣ Xác định vector size
    vector_size = len(embeddings.embed_query("test"))

    # 6️⃣ Tạo collection nếu chưa tồn tại
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE
            )
        )

    # 7️⃣ TẠO POINTS THỦ CÔNG
    points = []

    for idx, doc in enumerate(chunks):
        vector = embeddings.embed_query(doc.page_content)

        payload = {
            "text": doc.page_content,
            **doc.metadata
        }

        points.append(
            PointStruct(
                id=idx,
                vector=vector,
                payload=payload
            )
        )

    # 8️⃣ UPSERT VÀO QDRANT
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print(f"✅ Bước 3 hoàn tất: đã ingest {len(points)} vectors vào Qdrant")


if __name__ == "__main__":
    main()
