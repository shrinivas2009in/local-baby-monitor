# Local AI Baby Monitor Hub

A 100% local, privacy-first smart nursery monitor powered by **AMD Lemonade** on Ryzen AI. No video frames, audio, or sleep logs ever leave your local network.

## Architecture

```mermaid
flowchart LR
    Cam[Webcam / RTSP / Demo Clip] -->|OpenCV Frame Capture| FastAPI[FastAPI Hub<br/>server.py]
    FastAPI -->|Base64 Frame<br/>Every 10s| VLM[AMD Lemonade Server<br/>Qwen3.5-4B-GGUF]
    VLM -->|Structured JSON<br/>Posture & Airway| Rules[Deterministic Safety Rules<br/>vision_check.py]
    Rules -->|Log Events| DB[(SQLite<br/>data/monitor.db)]
    DB -->|Sleep History| LLM[AMD Lemonade Server<br/>Qwen3.5-9B-GGUF]
    FastAPI <-->|LAN Polling & Web Audio| UI[Mobile / Desktop Dashboard<br/>static/index.html]
```

## Key Features
- **Zero-Cloud Privacy:** All inference runs locally via the OpenAI-compatible AMD Lemonade API (`http://localhost:13305/api/v1`).
- **Multi-Model Orchestration:**
  - **`Qwen3.5-4B-GGUF`** evaluates overhead crib frames for sleep state, torso posture, head orientation, airway obstruction, and crib-rail climbing.
  - **`Qwen3.5-9B-GGUF`** synthesizes SQLite event logs into concise overnight or shift-change sleep summaries on demand.
- **Deterministic Safety Prioritization:** Separates objective visual classification from rule-based urgent alerting (`climbing_crib` > `face_covered` > `stomach_sleeping`).
- **LAN Dashboard & Web Audio Siren:** Responsive dark-mode UI accessible from any phone or laptop on your home Wi-Fi with instant Web Audio alarms.

## Quick Start

### 1. Prerequisites
- **AMD Lemonade Server** running locally on `http://localhost:13305` with `Qwen3.5-4B-GGUF` and `Qwen3.5-9B-GGUF` pulled.
- Python 3.11+

### 2. Install & Configure
```bash
git clone https://github.com/<YOUR_USERNAME>/local-baby-monitor.git
cd local-baby-monitor
pip install -r requirements.txt
cp .env.example .env
```

### 3. Generate Demo Video & Launch
```bash
python build_demo_video.py
python server.py
```
Open `http://localhost:8000` (or `http://<HOST_LAN_IP>:8000` on your phone) and click **Enable Alarm Sound**.
