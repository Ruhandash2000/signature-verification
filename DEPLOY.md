# Zero-Docker Online Deployment Guide

Deploy your **Signature Verification Workbench** 100% online with **no Docker required** so it runs 24/7 even when your PC is turned off:

| Layer | Platform | Notes |
| :--- | :--- | :--- |
| **Source Code** | **GitHub** | Push code + `backend/weights/siamese_sig.onnx` |
| **Database (Audit Logs)** | **Supabase** | Optional Postgres table (`supabase_schema.sql`) |
| **Backend API (CNN)** | **Render** or **Railway** | Native Python + **ONNX Runtime** (~120 MB RAM, no PyTorch needed!) |
| **Frontend UI** | **Cloudflare Pages** | Free global CDN serving `frontend/` |

---

## Step 1: Push Project to GitHub

`.gitignore` is already configured so `.venv/`, `data/raw/`, `data/real_signatures/`, `data/train/`, and `siamese_resume.pt` will **not** be uploaded.

```powershell
git init
git add .
git commit -m "Initial commit: Signature Verification Workbench"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

---

## Step 2: Set Up Supabase (Optional Database)

1. Create a new project at [supabase.com](https://supabase.com).
2. Open **SQL Editor → New Query**, paste the contents of `supabase_schema.sql`, and click **Run**.
3. Go to **Project Settings → API** and copy:
   - **Project URL** (`SUPABASE_URL`)
   - **service_role key** (`SUPABASE_SERVICE_ROLE_KEY`)

---

## Step 3: Deploy Backend (Render — Native Python, Zero Docker)

1. Sign in at [render.com](https://render.com) → **New + → Web Service**.
2. Connect your GitHub repository.
3. Render automatically reads `render.yaml` (or enter manually):
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install --upgrade pip && pip install -r requirements-deploy.txt`
   - **Start Command:** `uvicorn backend.app:app --host 0.0.0.0 --port $PORT`
4. Add Environment Variables:
   - `CORS_ORIGINS` → `*` *(or your exact Cloudflare Pages URL once created)*
   - `SUPABASE_URL` → *(from Step 2)*
   - `SUPABASE_SERVICE_ROLE_KEY` → *(from Step 2)*
   - `SUPABASE_TABLE` → `verifications`
5. Click **Create Web Service** and copy your live backend URL (e.g. `https://signature-verification-api.onrender.com`).

> **Railway alternative:** Connect the same GitHub repo — `Procfile` is already included (`web: uvicorn backend.app:app --host 0.0.0.0 --port $PORT`).

---

## Step 4: Deploy Frontend (Cloudflare Pages)

1. Open `frontend/config.js` and set your live backend URL (no trailing slash):
   ```js
   window.APP_CONFIG = {
     API_BASE_URL: "https://signature-verification-api.onrender.com",
   };
   ```
2. Commit and push the updated `frontend/config.js` to GitHub.
3. Go to **Cloudflare Dashboard → Workers & Pages → Create → Pages → Connect to Git**.
4. Select your GitHub repository and configure:
   - **Framework preset:** `None`
   - **Build command:** *(leave empty)*
   - **Build output directory:** `frontend`
5. Click **Save and Deploy** — your app is now live 24/7 on Cloudflare (`https://<project>.pages.dev`)!

*(Optional security hardening: once you have your Cloudflare URL, set `CORS_ORIGINS` on Render to `https://<project>.pages.dev`.)*
