rag-diabetes-chatbot/
│
├── docker-compose.yml
├── .env
│
├── app/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── main.py              # FastAPI entry
│   ├── ingest.py            # Nạp PDF → Qdrant
│   ├── rag.py               # Logic RAG
│   └── utils/
│       ├── pdf_loader.py
│       ├── chunker.py
│       └── prompt.py
│
├── data/
│   └── pdf/
│       └── tieuduong.pdf
│
└── qdrant_data/              # volume lưu vector
