# Driver Drowsiness Detection — Web App

FastAPI backend (loads your trained MobileNetV3 model + MTCNN face detector) +
plain HTML/CSS/JS frontend that uses the browser webcam.

## 1. Get your trained model out of Colab

In your Colab notebook, run:
```python
from google.colab import files
files.download('/content/mobilenet_v3_best.pth')
```
This downloads `mobilenet_v3_best.pth` to your computer. Move that file into:
```
drowsiness-webapp/backend/models/mobilenet_v3_best.pth
```

## 2. Backend setup (VS Code terminal)

```bash
cd drowsiness-webapp/backend
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

You should see `Uvicorn running on http://127.0.0.1:8000`.
Open `http://localhost:8000/health` in a browser — it should return JSON with
`"status": "ok"`. If you see a `FileNotFoundError` about the model, double
check step 1 — the `.pth` file must be inside `backend/models/`.

## 3. Frontend setup

No build step needed — it's plain HTML/CSS/JS.

- Easiest: in VS Code, install the **Live Server** extension, right-click
  `frontend/index.html` → "Open with Live Server".
- Or: `cd frontend` and run `python -m http.server 5500`, then open
  `http://localhost:5500`.

The frontend calls the API at `http://localhost:8000` by default — change
`API_URL` at the top of `frontend/script.js` if your backend runs elsewhere.

## 4. Use it

1. Open the frontend page in your browser.
2. It should show "API connected" at the top (confirms it can reach the backend).
3. Click **Start Monitoring** → allow camera access.
4. Every ~1.2s a frame is sent to `/predict`; the backend detects the face,
   crops eyes/mouth, classifies both, and returns the result.
5. If eyes-closed or yawning happens for 3 frames in a row, an alarm beep
   plays and the event is logged on the right.

## Project structure

```
drowsiness-webapp/
├── backend/
│   ├── main.py            FastAPI app, /predict and /health endpoints
│   ├── model.py           Model loading + MTCNN + prediction logic
│   ├── requirements.txt
│   └── models/
│       └── mobilenet_v3_best.pth   <- put your downloaded weights here
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
└── README.md
```

## Notes / things to improve later

- CORS is wide open (`allow_origins=["*"]`) — fine for a class project,
  tighten it before deploying anywhere public.
- No GPU needed to *run* the backend (MobileNetV3 is small), but training
  was done on Colab's GPU — inference here works fine on CPU, just a bit slower.
- The debounce (3 consecutive drowsy frames) avoids false alarms from a
  single bad frame; tune `DROWSY_STREAK_THRESHOLD` in `script.js` if it
  feels too sensitive or too slow.
