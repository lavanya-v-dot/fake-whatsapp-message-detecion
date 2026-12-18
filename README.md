# ChatSafe Web App

This version serves the mobile-style ChatSafe interface and sends message text to a FastAPI backend for classification by your fine-tuned RoBERTa model.

## Run on macOS

```bash
cd ChatSafe-WebApp
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://127.0.0.1:8000

On first startup, the backend downloads the model checkpoint from the existing GitHub release. This needs internet access and several hundred MB of disk space.

## Deploy

Push the folder to GitHub and create a Render Web Service from that repository. The included `render.yaml` provides the build and start commands. The service needs enough RAM and disk for PyTorch and the model; a small/free instance may not be sufficient.

## Important limitations

- This is a working web app prototype, not a replacement for WhatsApp or the phone's SMS app.
- It scans messages entered or simulated inside ChatSafe. It cannot automatically read other apps' private messages or intercept SMS/WhatsApp.
- Message text is sent to the ChatSafe server for analysis. This starter does not store scan text in a database.
- AI predictions can be wrong; users should still avoid suspicious links and never share OTPs or passwords.
