# Standalone Kaggle server for Lab 4 (YouTube Video Summarizer)
# First run: !pip install -q transformers torch fastapi uvicorn pyngrok nest_asyncio

import threading
import torch
import uvicorn
import nest_asyncio
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from pyngrok import ngrok
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

API_KEY = "my-secret-lab4-key"
NGROK_TOKEN = "YOUR_NGROK_AUTHTOKEN"

MODEL_NAME = "facebook/bart-large-cnn"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)


def summarize_text(text: str, max_length: int = 130) -> str:
    inputs = tokenizer(
        text,
        max_length=1024,
        truncation=True,
        return_tensors="pt"
    ).to(DEVICE)

    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=max_length,
        min_length=30,
        do_sample=False
    )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

# 3. FastAPI receiver (exact same pattern as the lecture)
app = FastAPI()

class GenerateRequest(BaseModel):
    prompt: str
    max_length: int = 130

@app.post("/generate")
def generate(req: GenerateRequest, authorization: str = Header(None)):
    if authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Unauthorized")

    summary = summarize_text(req.prompt, req.max_length)
    return {"response": summary}

# 4. Start server & open public ngrok URL
nest_asyncio.apply()
ngrok.set_auth_token(NGROK_TOKEN)
public_url = ngrok.connect(8000)

print("=" * 60)
print(f"Public Endpoint URL : {public_url.public_url}/generate")
print(f"API Key             : {API_KEY}")
print("=" * 60)

def run_server():
    uvicorn.run(app, host="0.0.0.0", port=8000)

threading.Thread(target=run_server, daemon=True).start()
