FROM python:3.11-slim

WORKDIR /app

# Cài đặt PyTorch với CUDA 12.1 support (phù hợp với driver CUDA 13.1)
# PyTorch với CUDA 12.1 tương thích với CUDA 13.1 (backward compatible)
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
