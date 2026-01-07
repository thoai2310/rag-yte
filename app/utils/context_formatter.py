def format_context_with_sources(results):
    """
    Chuẩn hóa context và citation từ Qdrant results
    """
    contexts = []
    sources = []

    for r in results:
        payload = r.payload or {}
        text = payload.get("text")
        page = payload.get("page")
        source = payload.get("source")

        if text:
            contexts.append(text)

        if page is not None and source:
            sources.append({
                "page": page,
                "source": source
            })

    return contexts, sources
