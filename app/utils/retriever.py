from qdrant_client import QdrantClient
from utils.embedder import get_embeddings

COLLECTION_NAME = "diabetes_docs"


def retrieve_chunks(question: str, top_k: int = 5):
    # STEP 4: dùng GPU để tăng tốc embedding
    embeddings = get_embeddings(device="cuda")

    # Embed câu hỏi -> List[float]
    query_vector = embeddings.embed_query(question)

    # Kết nối Qdrant
    client = QdrantClient(url="http://qdrant:6333")

    # ✅ API ĐÚNG CHO qdrant-client 1.16.x - sử dụng query_points() method
    # query_points() trả về QueryResponse với points có score và payload
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        with_vectors=False
    )

    return response.points
