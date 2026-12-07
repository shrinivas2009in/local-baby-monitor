import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI

from camera_stream import bytes_to_base64_url, grab_frame_bytes, reset_video_clock
from sleep_store import (
    compute_sleep_metrics,
    get_latest_event,
    get_recent_events,
    init_db,
    log_event,
)
from vision_check import analyze_frame

load_dotenv()

# Configuration
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
RTSP_URL = os.getenv("RTSP_URL", "1")
LEMONADE_BASE_URL = os.getenv("LEMONADE_BASE_URL", "http://localhost:13305/api/v1")
VISION_MODEL = os.getenv("VISION_MODEL", "Gemma-4-E2B-it-GGUF")
SUMMARY_MODEL = os.getenv("SUMMARY_MODEL", "Qwen3.5-9B-GGUF")
SAMPLE_INTERVAL_SEC = int(os.getenv("SAMPLE_INTERVAL_SEC", "10"))

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# Shared camera & inference state (prevents DirectShow lock collisions and model-swap thrashing)
camera_lock = threading.Lock()
analysis_lock = threading.Lock()
latest_frame_bytes: bytes | None = None
monitoring_active = False

# State-change debouncing trackers (2 consecutive frames required for "info" alert)
confirmed_sleep_state: str | None = None
pending_sleep_state: str | None = None
pending_state_count = 0
consecutive_stomach_count = 0

def capture_latest_frame() -> bytes | None:
    """Thread-safe capture that caches the latest JPEG bytes in memory."""
    global latest_frame_bytes
    with camera_lock:
        frame = grab_frame_bytes(RTSP_URL)
        if frame:
            latest_frame_bytes = frame
        return latest_frame_bytes


def warmup_vision_model() -> None:
    """Loads the vision model into Lemonade and resets the demo video clock to 00:00:00."""
    print(f"Warming up {VISION_MODEL} in Lemonade...")
    t0 = time.perf_counter()
    sample = capture_latest_frame()
    if sample:
        analyze_frame(bytes_to_base64_url(sample))
    reset_video_clock()
    print(f"Vision model ready in {time.perf_counter() - t0:.1f}s. Video clock reset to 00:00:00.")


def apply_state_change_rules(result: dict) -> dict:
    """Sets 'info' alerts when sleep_state changes for 2 consecutive samples."""
    global confirmed_sleep_state, pending_sleep_state, pending_state_count

    current_state = result.get("sleep_state", "unknown")
    if current_state == "unknown":
        return result

    if confirmed_sleep_state is None:
        confirmed_sleep_state = current_state
        return result

    if current_state == confirmed_sleep_state:
        pending_sleep_state = None
        pending_state_count = 0
        return result

    if current_state == pending_sleep_state:
        pending_state_count += 1
    else:
        pending_sleep_state = current_state
        pending_state_count = 1

    if pending_state_count >= 2:
        prev = confirmed_sleep_state
        confirmed_sleep_state = current_state
        pending_sleep_state = None
        pending_state_count = 0

        # Do not downgrade an existing urgent safety alert
        if result.get("alert_level") != "urgent":
            result["alert_level"] = "info"
            if current_state == "empty_crib":
                result["alert_type"] = "crib_empty"
            elif current_state == "asleep":
                result["alert_type"] = "baby_fell_asleep"
            elif prev == "asleep" and current_state in ("awake", "fussing_or_crying"):
                result["alert_type"] = "baby_woke_up"

    return result

def run_single_check() -> dict:
    """Captures one frame, runs vision analysis, applies rules, and logs to SQLite."""
    with analysis_lock:
        frame_bytes = capture_latest_frame()
        if not frame_bytes:
            raise RuntimeError(f"Could not capture frame from RTSP_URL={RTSP_URL}")

        data_url = bytes_to_base64_url(frame_bytes)
        result = analyze_frame(data_url)
        result = apply_state_change_rules(result)
        row_id = log_event(result)
        result["id"] = row_id
        return result


def monitoring_loop() -> None:
    """Background worker polling the camera on a steady SAMPLE_INTERVAL_SEC cadence."""
    print(f"Background monitor started (source={RTSP_URL}, interval={SAMPLE_INTERVAL_SEC}s)")
    while monitoring_active:
        t0 = time.perf_counter()
        try:
            res = run_single_check()
            elapsed = time.perf_counter() - t0
            print(
                f"({elapsed:.1f}s) [{res.get('sleep_state')}/{res.get('posture')}] "
                f"alert={res.get('alert_level')} -> {res.get('reason')}"
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            print(f"Monitoring tick error: {exc}")

        sleep_for = max(1, int(SAMPLE_INTERVAL_SEC - elapsed))
        for _ in range(sleep_for):
            if not monitoring_active:
                break
            time.sleep(1)

def frame_grabber_loop() -> None:
    """Continuously refreshes latest_frame_bytes in RAM every 2 seconds."""
    while monitoring_active:
        capture_latest_frame()
        time.sleep(2)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global monitoring_active
    init_db()
    warmup_vision_model()
    monitoring_active = True
    threading.Thread(target=frame_grabber_loop, daemon=True).start()
    threading.Thread(target=monitoring_loop, daemon=True).start()
    yield
    monitoring_active = False


app = FastAPI(title="Local AI Baby Monitor Hub", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_dashboard():
    global confirmed_sleep_state, pending_sleep_state, pending_state_count, consecutive_stomach_count
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    confirmed_sleep_state = None
    pending_sleep_state = None
    pending_state_count = 0
    consecutive_stomach_count = 0
    reset_video_clock()
    return FileResponse(index_file)


@app.get("/api/frame")
def get_frame():
    frame = latest_frame_bytes or capture_latest_frame()
    if not frame:
        return Response(status_code=503)
    return Response(
        content=frame,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/status")
def get_status():
    return {
        "monitoring_active": monitoring_active,
        "latest": get_latest_event(),
        "events": get_recent_events(limit=30),
    }


@app.post("/api/check")
def check_now():
    try:
        result = run_single_check()
        return {"status": "ok", "latest": result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/summary")
def create_sleep_summary(hours: float = 12.0):
    metrics = compute_sleep_metrics(hours=hours, sample_interval_sec=SAMPLE_INTERVAL_SEC)
    if metrics["total_samples"] == 0:
        return {"summary": "No sleep events recorded in the selected window yet."}

    condensed_events = [
        {
            "time": e["timestamp"],
            "state": e["sleep_state"],
            "posture": e["posture"],
            "alert": e["alert_type"] if e["alert_level"] != "none" else "none",
            "note": e["reason"],
        }
        for e in metrics["events"][-60:]
    ]

    prompt = (
        "Summarize this baby monitor sleep log in 4-6 concise bullet points for a parent. "
        "Include total estimated sleep/awake time, any wake-ups, and any urgent safety alerts.\n\n"
        f"Metrics: { {k: v for k, v in metrics.items() if k != 'events'} }\n"
        f"Timeline: {condensed_events}"
    )

    try:
        print(f"Generating summary with {SUMMARY_MODEL} across {metrics['total_samples']} events...")
        with analysis_lock:
            client = OpenAI(base_url=LEMONADE_BASE_URL, api_key="lemonade", timeout=120.0)
            resp = client.chat.completions.create(
                model=SUMMARY_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful, concise nursery sleep assistant. Output only the bulleted summary.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=250,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            raw_text = resp.choices[0].message.content or ""
            clean_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

            # Reload vision model into Lemonade before releasing the lock
            warmup_vision_model()

        if not clean_text:
            clean_text = (
                f"Logged {metrics['total_samples']} samples: "
                f"~{metrics['estimated_asleep_minutes']} min asleep, "
                f"~{metrics['estimated_awake_minutes']} min awake, "
                f"{metrics['urgent_alert_count']} urgent alerts."
            )

        print("Summary generated successfully.")
        return {"summary": clean_text, "metrics": metrics}
    except Exception as exc:
        print(f"Summary generation error: {exc}")
        raise HTTPException(status_code=500, detail=f"Summary generation failed: {exc}")


@app.get("/api/health")
def health_check():
    return {"status": "healthy", "rtsp_url": RTSP_URL, "monitoring_active": monitoring_active}


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)