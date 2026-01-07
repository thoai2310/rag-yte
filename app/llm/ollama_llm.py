import requests
import time

OLLAMA_BASE_URL = "http://ollama:11434"
OLLAMA_GENERATE_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
MODEL_NAME = "qwen2.5:7b"

# Flag để chỉ check/pull model một lần
_model_checked = False


def wait_for_ollama(max_retries=30, retry_delay=2):
    """Đợi Ollama service sẵn sàng"""
    for i in range(max_retries):
        try:
            response = requests.get(OLLAMA_TAGS_URL, timeout=5)
            if response.status_code == 200:
                print("✅ Ollama service đã sẵn sàng")
                return True
        except requests.exceptions.RequestException:
            pass
        
        if i < max_retries - 1:
            print(f"⏳ Đợi Ollama service sẵn sàng... ({i+1}/{max_retries})")
            time.sleep(retry_delay)
    
    raise Exception("Ollama service không sẵn sàng sau khi đợi")


def ensure_model_exists():
    """Đảm bảo model đã được pull về (chỉ check một lần)"""
    global _model_checked
    
    if _model_checked:
        return
    
    try:
        response = requests.get(OLLAMA_TAGS_URL, timeout=10)
        if response.status_code == 200:
            models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in models]
            
            if MODEL_NAME not in model_names:
                print(f"📥 Model {MODEL_NAME} chưa có, đang pull...")
                pull_response = requests.post(
                    f"{OLLAMA_BASE_URL}/api/pull",
                    json={"name": MODEL_NAME},
                    timeout=600
                )
                pull_response.raise_for_status()
                print(f"✅ Đã pull model {MODEL_NAME}")
            else:
                print(f"✅ Model {MODEL_NAME} đã sẵn sàng")
        
        _model_checked = True
    except requests.exceptions.RequestException as e:
        print(f"⚠️ Không thể kiểm tra model: {e}")


def generate_answer(prompt: str) -> str:
    # Đợi Ollama sẵn sàng
    wait_for_ollama()
    
    # Đảm bảo model đã được pull (chỉ check một lần)
    ensure_model_exists()
    
    # Generate answer
    response = requests.post(
        OLLAMA_GENERATE_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "top_p": 0.9
            }
        },
        timeout=180
    )

    response.raise_for_status()
    return response.json()["response"]
