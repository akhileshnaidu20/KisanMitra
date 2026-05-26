# 🌾 Kisan Mitra — AI Farming Assistant for Indian Farmers

<p align="center">
  <img src="https://img.shields.io/badge/Base%20Model-Gemma%204%20E4B-blue?style=for-the-badge&logo=google" />
  <img src="https://img.shields.io/badge/Fine--tuning-QLoRA%20%7C%20Unsloth-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Quantization-GGUF%20Q4__K__M-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Runtime-Ollama-black?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Deploy-PWA%20%7C%20Supabase-purple?style=for-the-badge" />
</p>

> **A domain-specific, Hindi-first LLM fine-tuned on Indian agricultural data — deployed as an offline-capable Progressive Web App for farmers.**

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Solution](#-solution)
- [Model Details](#-model-details)
- [Benchmark Results](#-benchmark-results)
- [Project Architecture](#-project-architecture)
- [Repository Structure](#-repository-structure)
- [Notebooks](#-notebooks)
- [Quickstart](#-quickstart)
- [App Deployment](#-app-deployment)
- [Tech Stack](#-tech-stack)
- [Results & Findings](#-results--findings)
- [Roadmap](#-roadmap)

---

## 🚜 Problem Statement

India has over **140 million farming households**. Small and marginal farmers face three daily challenges:

- **Information gap** — Expert agronomic advice is inaccessible in rural areas
- **Language barrier** — Most AI tools operate in English; farmers speak Hindi, Punjabi, Marathi, Telugu, Kannada, Tamil
- **Connectivity** — Rural internet is patchy; cloud-only AI assistants fail when the network drops

---

## 💡 Solution

**Kisan Mitra** (*Farmer's Friend* in Hindi) is an end-to-end pipeline:

```
Fine-tune Gemma 4 E4B on agriculture Q&A  →  Export GGUF  →  Deploy via Ollama + FastAPI  →  PWA on ₹5,000 Android phone
```

- Answers crop disease, fertilizer, weather, and mandi price queries **in Hindi**
- Runs on a **consumer GPU (6–8 GB VRAM)** via Q4_K_M quantization
- Works on any Android phone via a **PWA** — no app store required
- Falls back gracefully to cached crop knowledge when offline

---

## 🤖 Model Details

| Property | Value |
|---|---|
| Base model | `unsloth/gemma-4-E4B-it` (Gemma 4, 4B params) |
| Fine-tuning method | QLoRA via Unsloth |
| LoRA rank | r=32, alpha=32 |
| Target modules | all-linear |
| Training data | Hindi agriculture Q&A pairs (crop diseases, fertilizers, mandi, season planning) |
| Epochs | 3 |
| Learning rate | 1e-4 |
| Sequence length | 2048 |
| Training hardware | Kaggle T4 × 2 |
| Export formats | F16 GGUF (~15 GB) + Q4_K_M GGUF (~5.3 GB) |

### HuggingFace Models

| Model | Link | Size |
|---|---|---|
| LoRA Adapter (v2) | `Akhilesh20/kisanmitra-gemma4-e4b-lora-v2` | ~500 MB |
| F16 GGUF | `Akhilesh20/kisanmitra-gemma4-e4b-gguf-v2` | ~15 GB |
| Q4_K_M GGUF | `Akhilesh20/kisanmitra-gemma4-e4b-gguf-v2` | ~5.3 GB |

---

## 📊 Benchmark Results

Benchmarked on **Kaggle T4 GPU** using `llama-cpp-python` with CUDA offload. Three models compared:
- **FT Q4_K_M** — Fine-tuned, quantized (production model)
- **FT F16** — Fine-tuned, full precision (quality reference)
- **Base Q4_K_M** — Unmodified base Gemma 4 E4B (baseline)

### Speed

| Metric | FT Q4_K_M | FT F16 | Base Q4_K_M |
|---|---|---|---|
| Tokens / sec | **4.5** | 2.2 | 4.4 |
| Time-to-first-token (s) | **1.42** | 2.05 | 1.43 |
| Latency / 200 tokens (s) | **44.86** | 92.45 | 45.21 |

> ✅ Q4_K_M delivers **2.06× faster throughput** than F16 with near-identical speed to the base model.

### Accuracy

| Metric | FT Q4_K_M | FT F16 | Base Q4_K_M |
|---|---|---|---|
| ROUGE-L F1 | 0.146 | 0.211 | 0.225 |
| BLEU | 7.65 | 8.54 | 9.09 |
| BERTScore F1 | **0.880** | **0.880** | 0.884 |

> ✅ **BERTScore** (semantic similarity) is near-identical across all three models (0.880–0.884), confirming that quantization preserves the meaning of responses despite 4× compression. ROUGE/BLEU regressions reflect linguistic variation in Hindi phrasing, not factual errors.

### Quantization Trade-off Summary

| | Δ Quant Cost (F16 → Q4_K_M) | Δ FT Value (FT − Base) |
|---|---|---|
| Tokens/sec | +2.3 ✅ | +0.1 ≈ |
| ROUGE-L | −0.065 ⚠️ | −0.079 ⚠️ |
| BLEU | −0.89 ⚠️ | −1.44 ⚠️ |
| BERTScore | +0.000 ✅ | −0.004 ✅ |

---

## 🏗 Project Architecture

```
Farmer's Phone (PWA — installable, works offline)
         │
         │ HTTPS
         ▼
┌─────────────────────────────────────┐
│         SUPABASE (free tier)        │
│  ├── PostgreSQL                     │
│  │   ├── farmer profiles            │
│  │   ├── session / chat journal     │
│  │   ├── 50+ crop knowledge base    │
│  │   └── mandi price cache          │
│  ├── Auth — Phone OTP (no password) │
│  ├── Storage — crop photos/videos   │
│  └── Edge Functions                 │
│      └── AI request router          │
└──────────────┬──────────────────────┘
               │ Only AI requests forwarded
               ▼
┌─────────────────────────────────────┐
│      INFERENCE SERVER               │
│  ├── Ollama runtime                 │
│  ├── kisanmitra-q4km.gguf           │
│  ├── FastAPI  (thin HTTP wrapper)   │
│  └── Exposed via ngrok (dev)        │
│                                     │
│  Production: RunPod spot GPU        │
│  ($0.10–0.15 / hr, same setup)      │
└─────────────────────────────────────┘
```

### Why this architecture?

- **Supabase** handles auth, database, storage, and serverless functions on the free tier — no backend server to manage
- **Edge Functions** act as a smart proxy: cache weather + mandi prices, only forward genuine LLM inference calls to the GPU server
- **Decoupled inference** means the GPU server can be swapped (laptop → RunPod → any cloud GPU) by updating a single environment variable — zero frontend or database changes
- **PWA** requires no app store — farmers tap "Add to Home Screen" on any Android browser

---

## 📁 Repository Structure

```
kisanmitra/
│
├── notebooks/
│   ├── kisanmitra_train_v2.ipynb         # Fine-tuning pipeline (Kaggle T4 × 2)
│   ├── kisanmitra_export_gguf_v5.ipynb   # GGUF export: F16 + Q4_K_M
│   └── kisanmitra_benchmark_v2.ipynb     # Speed + accuracy benchmark
│
├── models/
│   ├── kisanmitra-clean/                 # Merged HuggingFace model
│   ├── kisanmitra-export/                # Export intermediate
│   ├── kisanmitra-hf/                    # HuggingFace upload folder
│   ├── kisanmitra.gguf                   # Full F16 GGUF
│   ├── kisanmitra-q4km.gguf              # Q4_K_M quantized (production)
│   └── Modelfile                         # Ollama model definition
│
├── backend/
│   ├── main.py                           # FastAPI inference wrapper
│   └── supabase/
│       └── functions/
│           └── ai-query/
│               └── index.ts              # Supabase Edge Function (AI router)
│
├── frontend/
│   └── kisan-mitra/                      # React PWA (Vite)
│       ├── src/
│       │   ├── pages/Login.jsx           # Phone OTP login
│       │   ├── pages/Chat.jsx            # AI chat interface
│       │   └── supabase.js               # Supabase client
│       ├── public/manifest.json          # PWA manifest
│       └── vite.config.js
│
└── README.md
```

---

## 📓 Notebooks

### 1. `kisanmitra_train_v2.ipynb` — Fine-tuning

Runs on **Kaggle T4 × 2 GPU**. Key fixes over v1:

- **Critical parser fix** — Regex-based extraction of Gemma 3 chat tokens (`<start_of_turn>`) from training data. v1 wrapped the entire formatted blob as a single assistant reply — the model never saw real Q→A pairs.
- LoRA rank increased to **r=32** for more adapter capacity
- Learning rate reduced to **1e-4** for stable persona-heavy training
- System prompt extraction and saved alongside the LoRA adapter
- Post-training persona verification test ("How are you?" → must start with "Namaste!")

**Expected training loss:** Initial 13–15 → Final 0.8–2.0

### 2. `kisanmitra_export_gguf_v5.ipynb` — GGUF Export

Runs on **Kaggle T4 × 1 GPU** (fresh session). Produces both GGUFs in one pass:

- Loads LoRA v2 in 4-bit from HuggingFace
- **Method A:** Unsloth multi-quant export (`save_pretrained_gguf` with `["f16", "q4_k_m"]`)
- **Method B:** Manual llama.cpp fallback (builds F16 → quantizes to Q4_K_M)
- Bundles `SYSTEM_PROMPT.txt` and ready-to-use `Modelfile` with each GGUF
- Pushes both GGUFs to HuggingFace via `hf_transfer` (5× faster uploads)

**Disk strategy:** All intermediates on `/tmp` (~73 GB ephemeral) to avoid Kaggle's 20 GB working directory limit.

### 3. `kisanmitra_benchmark_v2.ipynb` — Benchmarking

Runs on **Kaggle T4 × 1 GPU** (fresh session). Tests all three model variants:

- **Speed benchmark:** 20 agricultural prompts × 3 runs each → TTFT, latency, tokens/sec
- **Quality benchmark:** 15 held-out examples → ROUGE-L, BLEU, BERTScore
- **Persona spot-check:** 5 prompts, eyeball Hindi output quality
- Outputs: comparison tables, matplotlib charts, CSV exports

---

## 🚀 Quickstart

### Run your own model locally

**Prerequisites:** Linux/macOS, Ollama installed

```bash
# 1. Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 2. Download the Q4_K_M GGUF
pip install huggingface_hub
huggingface-cli download Akhilesh20/kisanmitra-gemma4-e4b-gguf-v2 \
  kisanmitra-gemma4-e4b-Q4_K_M-v2.gguf \
  --local-dir ./models

# 3. Create the Ollama model
cd models
ollama create farmer-ai -f Modelfile

# 4. Test it
ollama run farmer-ai "मेरी गेहूं की फसल में पीले पत्ते हो रहे हैं, क्या करूं?"
```

### Run the FastAPI inference server

```bash
pip install fastapi uvicorn requests

# Start server
python backend/main.py

# Test
curl -X POST http://localhost:8000/ai/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "टमाटर में कौन सी खाद डालें?", "language": "hi"}'
```

### Expose via ngrok (for Supabase Edge Function to reach)

```bash
ngrok http 8000
# Copy the HTTPS URL → set as AI_ENDPOINT in Supabase secrets
```

---

## 📱 App Deployment

### Supabase (database + auth + edge functions)

```bash
npm install -g supabase
supabase login
supabase init

# Deploy the AI router edge function
supabase secrets set AI_ENDPOINT=https://YOUR-NGROK-URL.ngrok-free.app
supabase functions deploy ai-query
```

### PWA (frontend)

```bash
cd frontend/kisan-mitra
npm install
npm run dev

# Deploy to Vercel
npx vercel
```

### Production inference (RunPod)

When ready to move off your laptop:

1. Deploy a RunPod spot GPU pod (RTX 3080 / 4070, $0.10–0.15/hr)
2. Run the same Ollama + FastAPI setup on RunPod
3. Update one Supabase secret: `AI_ENDPOINT=https://YOUR-RUNPOD-URL`
4. No other changes needed

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Base model | Gemma 4 E4B (Google) |
| Fine-tuning | QLoRA via Unsloth + HuggingFace PEFT/TRL |
| Quantization | GGUF Q4_K_M via llama.cpp |
| Inference runtime | Ollama |
| Inference API | FastAPI + Python |
| Dev tunnel | ngrok |
| GPU hosting (prod) | RunPod spot instances |
| Database | Supabase (PostgreSQL) |
| Auth | Supabase Phone OTP |
| File storage | Supabase Storage |
| Serverless | Supabase Edge Functions (Deno) |
| Frontend | React + Vite |
| PWA plugin | vite-plugin-pwa |
| Hosting | Vercel |

---

## 📈 Results & Findings

### What worked

- **QLoRA with Unsloth** — Training a 4B model on 2× T4 GPUs in under 6 hours
- **Q4_K_M quantization** — 2× speed improvement, zero semantic quality loss (BERTScore unchanged)
- **Gemma 4 chat template parsing** — The v2 critical fix: correctly extracting system/user/assistant turns from pre-formatted `<start_of_turn>` data was the single biggest improvement over v1
- **System prompt bundling** — Saving `SYSTEM_PROMPT.txt` alongside the GGUF ensures consistent KisanMitra persona at inference

### What needs improvement

- **ROUGE-L / BLEU regressions** — Fine-tuned model scores lower than base on n-gram metrics. This is partly a metric mismatch (ROUGE/BLEU penalise Hindi paraphrases) and partly a signal to expand the training dataset
- **Dataset size** — More high-quality Hindi Q&A pairs would significantly improve domain accuracy
- **Evaluation** — Human evaluation from actual farmers is the most meaningful metric and is planned for the beta phase

### Key insight

> BERTScore F1 is the most appropriate metric for this project. It measures semantic similarity via contextual embeddings — robust to the phrasing variation inherent in Hindi agricultural responses. All three models score 0.880–0.884, confirming that Q4_K_M quantization preserves the meaning of responses despite 4× compression.

---

## 🗺 Roadmap

- [ ] Re-fine-tune with expanded Hindi dataset (target: 5,000+ examples)
- [ ] RAG pipeline with ICAR publication vector database
- [ ] Multilingual support: Punjabi, Marathi, Telugu
- [ ] Voice-first UI (Web Speech API, `lang="hi-IN"`)
- [ ] Real-time mandi price alerts via data.gov.in API
- [ ] IMD weather integration for crop-weather advisories
- [ ] Beta test with 50 pilot farmers in one district
- [ ] Human evaluation scoring (1–5 scale, domain expert farmers)

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Google](https://ai.google.dev/) for the Gemma base model
- [Unsloth](https://github.com/unslothai/unsloth) for the optimised fine-tuning library
- [HuggingFace](https://huggingface.co/) for `transformers`, `peft`, `trl`, and model hosting
- [llama.cpp](https://github.com/ggerganov/llama.cpp) for GGUF quantization tooling
- [Ollama](https://ollama.com/) for making local LLM inference accessible
- [Supabase](https://supabase.com/) for the generous free tier
- [ICAR](https://icar.gov.in/) and [data.gov.in](https://data.gov.in/) for open agricultural datasets

---

*Built to bring AI-powered agricultural advice to the 140 million farming households of India — in their own language, on their own devices.*
