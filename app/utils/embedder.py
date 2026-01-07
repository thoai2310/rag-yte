from langchain_huggingface import HuggingFaceEmbeddings


def get_embeddings(device: str = "cuda"):
    """
    Trả về embedding model.
    - device="cuda": dùng cho ingest
    - device="cpu": dùng cho retrieval
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={
            "device": device
        },
        encode_kwargs={
            "batch_size": 32 if device == "cuda" else 1,
            "normalize_embeddings": True
        }
    )
    return embeddings
