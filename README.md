# Freelancer Reward Prediction — App

A trained ML model (SVC) that predicts whether a freelancer should receive a reward,
served as a **FastAPI** backend with a **Streamlit** frontend, deployable on **Railway**.

```
.
├── machine_learning_events.ipynb   # the notebook that trained the model
├── events_dataset_dirty.csv        # raw training data
├── backend/                        # FastAPI service (serves the model)
│   ├── main.py
│   ├── reward_model.pkl            # trained SVC
│   ├── scaler.pkl                  # fitted StandardScaler
│   ├── requirements.txt
│   └── Procfile
└── frontend/                       # Streamlit service (the form UI)
    ├── app.py
    ├── requirements.txt
    └── Procfile
```

The model needs **10 features**, but the user only enters **6**. The backend recreates the
4 engineered features (`completed_events`, `points_per_event`, `high_availability`,
`exp_rating`) exactly as the notebook did, then scales and predicts.

---

## Run locally

Open **two terminals**.

**1. Backend (FastAPI)**
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
- API docs: http://localhost:8000/docs

**2. Frontend (Streamlit)**
```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py
```
- App: http://localhost:8501 (talks to the backend at `http://localhost:8000` by default)

---

## Deploy on Railway

Push this folder to a GitHub repo first. Then in Railway you create **two services** from
the same repo.

### Service 1 — Backend (FastAPI)
1. **New Project → Deploy from GitHub repo** → pick this repo.
2. In the service **Settings → Root Directory**, set: `backend`
3. Railway auto-detects Python and uses the `Procfile`
   (`uvicorn main:app --host 0.0.0.0 --port $PORT`).
4. After it deploys, go to **Settings → Networking → Generate Domain**.
   Copy the URL, e.g. `https://your-backend.up.railway.app`.

### Service 2 — Frontend (Streamlit)
1. In the **same project**, click **New → GitHub Repo** → pick the same repo again.
2. **Settings → Root Directory**, set: `frontend`
3. **Settings → Variables**, add:
   ```
   API_URL = https://your-backend.up.railway.app
   ```
   (the backend URL from above)
4. **Settings → Networking → Generate Domain** to get the public frontend URL.

Open the frontend URL — fill the form, click **Predict**, see the result. ✅

> **Note:** `API_URL` is what connects the two services. If predictions fail with a
> "could not reach the API" message, double-check that variable.
