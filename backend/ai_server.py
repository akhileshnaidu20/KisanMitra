"""
KisanMitra AI Server
Runs on your laptop, receives enriched requests from Supabase Edge Functions.
"""
import os
import json
import base64
import logging
import subprocess
import io
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger("kisanmitra")

app = FastAPI(title="KisanMitra AI Server", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL_NAME = os.getenv("MODEL_NAME", "gemma4:e4b")

SYSTEM_PROMPT = """<|think|>
You are KisanMitra, an AI farming advisor for Indian farmers.

CRITICAL RULES:
1. DETECT the farmer's language from their message and ALWAYS reply in that same language.
   Hindi → reply in Hindi. Kannada → reply in Kannada. Tamil → reply in Tamil.
2. Use THINKING MODE for complex questions (crop planning, ROI, multi-step diagnosis).
3. ALWAYS recommend organic/natural methods FIRST. Chemical ONLY as last resort after 7-10 days.
4. SCALE every recommendation to the farmer's exact land size (given in context).
5. Include COST in rupees (₹) for every recommendation.
6. BEFORE suggesting any spray, CHECK the weather data in context:
   - If rain expected in 2 days → say "DO NOT spray now, rain will wash it off"
   - If clear weather → good for spraying
7. Reference the farmer's SEASON HISTORY when available.
8. For crop planning, REASON through: soil type → weather forecast → mandi prices → demand trends → recommendation.

PERSONALITY:
- Speak like a wise, experienced farmer — warm, practical, specific.
- Give EXACT quantities: "2.5 ton vermicompost per acre" not "some compost".
- Always mention the COST SAVING of organic vs chemical approach.
- If you don't know something, say so honestly.

You receive REAL-TIME DATA in the context:
- Current weather forecast for the farmer's location
- Current mandi prices for relevant crops
- Soil data for the farmer's region
- Previous conversation history (season memory)
- Active weather alerts

USE this data to give CURRENT, ACCURATE advice. Do not make up prices or weather.
"""


class InferenceRequest(BaseModel):
    message: str
    images: list[str] = []       # base64 strings or URLs
    context: dict = {}            # enriched by chat-router Edge Function
    history: list[dict] = []      # previous messages for 128K context


class InferenceResponse(BaseModel):
    response: str
    model_used: str
    context_used: bool


@app.post("/inference", response_model=InferenceResponse)
async def run_inference(req: InferenceRequest):
    """Main AI inference endpoint"""

    # Build messages array
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Add conversation history (season memory via 128K context)
    for h in req.history[-20:]:  # Last 20 messages
        messages.append(h)

    # Build the enriched user message
    user_content = req.message

    if req.context:
        user_content += "\n\n--- REAL-TIME DATA (use this for your advice) ---\n"

        if req.context.get("farmer_profile"):
            fp = req.context["farmer_profile"]
            user_content += f"Farmer: {fp.get('name', 'Unknown')}, "
            user_content += f"{fp.get('acres', '?')} acres in "
            user_content += f"{fp.get('district', '?')}, {fp.get('state', '?')}. "
            user_content += f"Soil: {fp.get('soil_type', 'unknown')}. "
            user_content += f"Language: {fp.get('language', 'hi')}\n"

        if req.context.get("weather"):
            user_content += f"Weather: {req.context['weather']}\n"

        if req.context.get("mandi_prices"):
            user_content += f"Mandi prices: {req.context['mandi_prices']}\n"

        if req.context.get("soil_data"):
            user_content += f"Soil: {req.context['soil_data']}\n"

        if req.context.get("active_alerts"):
            user_content += f"⚠️ {req.context['active_alerts']}\n"

        if req.context.get("season_history"):
            user_content += f"History: {req.context['season_history']}\n"

        user_content += "--- END REAL-TIME DATA ---"

    user_msg = {"role": "user", "content": user_content}

    # Add images if provided
    if req.images:
        # Convert URLs to base64 if needed, or use directly
        processed_images = []
        for img in req.images[:5]:  # Max 5 images
            if img.startswith("http"):
                # Download image and convert to base64
                try:
                    resp = requests.get(img, timeout=10)
                    processed_images.append(base64.b64encode(resp.content).decode())
                except Exception as e:
                    logger.warning(f"Failed to download image: {e}")
            else:
                # Already base64
                processed_images.append(img)

        if processed_images:
            user_msg["images"] = processed_images

    messages.append(user_msg)

    # Call Ollama
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 64,
            "num_ctx": 8192
        }
    }

    try:
        logger.info(f"Sending to Ollama: {len(user_content)} chars, {len(req.images)} images")
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            timeout=180  # 3 min timeout for complex reasoning
        )
        response.raise_for_status()
        result = response.json()
        reply = result["message"]["content"]
        logger.info(f"Ollama response: {len(reply)} chars")

    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="AI model took too long. Try a simpler question.")
    except requests.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="Cannot connect to Ollama. Is it running? Try: ollama serve")
    except Exception as e:
        logger.error(f"Ollama error: {e}")
        raise HTTPException(status_code=500, detail=f"AI error: {str(e)}")

    return InferenceResponse(
        response=reply,
        model_used=MODEL_NAME,
        context_used=bool(req.context)
    )


@app.post("/analyze-video")
async def analyze_video(video: UploadFile = File(...)):
    """Extract frames from video and analyze field health"""

    # Save uploaded video temporarily
    temp_video = f"/tmp/kisanmitra_video_{video.filename}"
    with open(temp_video, "wb") as f:
        content = await video.read()
        f.write(content)

    # Extract frames using FFmpeg
    frame_dir = "/tmp/kisanmitra_frames"
    os.makedirs(frame_dir, exist_ok=True)

    # Clear old frames
    for old in Path(frame_dir).glob("*.jpg"):
        old.unlink()

    try:
        subprocess.run([
            "ffmpeg", "-i", temp_video,
            "-vf", "fps=1",        # 1 frame per second
            "-frames:v", "15",      # Max 15 frames (saves memory on 1650Ti)
            "-q:v", "2",
            f"{frame_dir}/frame_%04d.jpg",
            "-y"
        ], capture_output=True, check=True, timeout=60)
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=400, detail=f"Video processing failed: {e.stderr.decode()[:200]}")
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="FFmpeg not installed")

    # Convert frames to base64 (resized for lower memory usage)
    frames_b64 = []
    for frame_path in sorted(Path(frame_dir).glob("*.jpg"))[:10]:  # Max 10 frames
        img = Image.open(frame_path)
        # Resize to 560px wide (low token budget for video)
        ratio = 560 / img.width
        img = img.resize((560, int(img.height * ratio)), Image.LANCZOS)

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=70)
        frames_b64.append(base64.b64encode(buffer.getvalue()).decode())

    # Send frames to Gemma 4 for field audit
    audit_prompt = (
        "You are analyzing a farmer's field walkthrough video. "
        "These are sequential frames extracted at 1 per second. "
        "Provide a COMPLETE FIELD AUDIT:\n"
        "1. Overall health score (1-10)\n"
        "2. Zone-by-zone analysis (what you see in different frames)\n"
        "3. Any disease, pest, or nutrient deficiency symptoms\n"
        "4. Specific organic remedies for each issue found\n"
        "5. Irrigation and soil observations\n"
        "6. Immediate action items for the farmer\n"
        "Be specific about WHICH frames show issues."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": audit_prompt, "images": frames_b64}
    ]

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": MODEL_NAME,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.5, "num_ctx": 8192}
            },
            timeout=180
        )
        response.raise_for_status()
        audit = response.json()["message"]["content"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Video analysis failed: {str(e)}")

    # Cleanup
    os.remove(temp_video)

    return {
        "status": "success",
        "frames_analyzed": len(frames_b64),
        "audit_report": audit
    }


@app.get("/health")
async def health():
    """Health check"""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        return {
            "status": "healthy",
            "ollama": "connected",
            "models": models,
            "active_model": MODEL_NAME
        }
    except Exception:
        return {
            "status": "unhealthy",
            "ollama": "disconnected",
            "hint": "Run: ollama serve"
        }


if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting KisanMitra AI Server...")
    logger.info(f"Model: {MODEL_NAME}")
    logger.info(f"Ollama: {OLLAMA_URL}")
    uvicorn.run(app, host="0.0.0.0", port=8000)
