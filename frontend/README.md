# ECHOES Frontend — Vercel Deployment Guide

## Vercel Project Configuration
- **Root Directory:** `frontend`
- **Framework Preset:** `Vite`
- **Install Command:** `npm ci`
- **Build Command:** `npm run build`
- **Output Directory:** `dist`
- **SPA Routing:** Configured in `vercel.json` (rewrites all routes to `/index.html`).

## Environment Variables
Set in **Vercel Dashboard → Project Settings → Environment Variables** (for Production & Preview):

| Variable | Required | Example Value | Notes |
|---|---|---|---|
| `VITE_API_BASE_URL` | Yes | `https://<owner>-<space>.hf.space` | Public HTTPS URL of your Hugging Face Docker Space backend (no trailing slash). Must also be listed in the backend's `ECHOES_CORS_ORIGINS`. |

> **Local Development:** Copy `.env.example` to `.env` (`VITE_API_BASE_URL=http://127.0.0.1:7860`). Never commit `.env` or `.env.production` files.
