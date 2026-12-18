from pathlib import Path
import os, shutil, tempfile, zipfile
from pathlib import PurePosixPath
from urllib.request import Request, urlopen

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
MODEL_DIR = Path(os.environ.get("PHISHING_MODEL_DIR", ROOT / "models" / "roberta-phishing"))
MODEL_URL = "https://github.com/krishitha11/Phishing/releases/download/v0.1.0/roberta-phishing-model.zip"
REQUIRED = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}

app = FastAPI(title="ChatSafe API", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
tokenizer = None
model = None

class ScanRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)

def download_checkpoint():
    if MODEL_DIR.exists():
        raise RuntimeError(f"Incomplete model folder exists: {MODEL_DIR}")
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chatsafe-") as tmp:
        archive_path = Path(tmp) / "model.zip"
        staging = Path(tmp) / "checkpoint"
        req = Request(MODEL_URL, headers={"User-Agent": "ChatSafe"})
        with urlopen(req, timeout=180) as response, archive_path.open("wb") as out:
            shutil.copyfileobj(response, out)
        staging.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            for item in archive.infolist():
                rel = PurePosixPath(item.filename)
                if rel.is_absolute() or ".." in rel.parts:
                    raise RuntimeError("Unsafe model archive path.")
                dest = staging.joinpath(*rel.parts)
                if item.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(item) as source, dest.open("wb") as target:
                        shutil.copyfileobj(source, target)
        missing = REQUIRED - {p.name for p in staging.iterdir() if p.is_file()}
        if missing:
            raise RuntimeError("Model archive missing: " + ", ".join(sorted(missing)))
        shutil.copytree(staging, MODEL_DIR)

@app.on_event("startup")
def load_model():
    global tokenizer, model
    if not MODEL_DIR.is_dir():
        download_checkpoint()
    missing = REQUIRED - {p.name for p in MODEL_DIR.iterdir() if p.is_file()}
    if missing:
        raise RuntimeError("Model checkpoint missing: " + ", ".join(sorted(missing)))
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model.eval()

@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/api/scan")
def scan(request: ScanRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="AI model is loading; try again shortly.")
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Enter a message to scan.")
    try:
        inputs = tokenizer(text, truncation=True, max_length=256, padding=True, return_tensors="pt")
        with torch.inference_mode():
            probs = torch.softmax(model(**inputs).logits, dim=-1)[0].tolist()
        if len(probs) != 2:
            raise ValueError("Expected a binary Safe/Spam model.")
        score = float(probs[1])
        verdict = "spam" if score >= 0.5 else "safe"
        reason = ("The trained AI model found patterns associated with phishing or spam."
                  if verdict == "spam" else
                  "The trained AI model did not classify this message as spam.")
        return {"verdict": verdict, "score": score, "explanation": [reason]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Message analysis failed: {exc}") from exc
