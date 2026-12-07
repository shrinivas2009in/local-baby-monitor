import base64
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LEMONADE_BASE_URL = os.getenv("LEMONADE_BASE_URL", "http://localhost:13305/api/v1")
VISION_MODEL = os.getenv("VISION_MODEL", "Gemma-4-E2B-it-GGUF")
DEBUG_FRAME_PATH = Path(__file__).resolve().parent / "data" / "last_vlm_input.jpg"

SYSTEM_PROMPT = """You are a nursery camera vision classifier.
Inspect the image objectively and respond with ONLY a valid JSON object:
{
  "observation": "brief factual description of the baby's body and head position",
  "sleep_state": "asleep | awake | fussing_or_crying | empty_crib | unknown",
  "torso_posture": "back | side | stomach | upright_or_climbing | not_applicable | unknown",
  "head_orientation": "facing_up | turned_side | facing_down | not_applicable | unknown",
  "face_covered": false,
  "climbing_crib": boolean,
}

Definitions:
- "torso_posture": Judge strictly by the baby's chest, shoulders, and hips—regardless of which way the head is turned.
  - "back": chest and front of torso facing upward.
  - "side": resting on one shoulder and hip.
  - "stomach": chest and stomach against the mattress, with the back or shoulder blades facing upward (even if the head is turned to the side).
  - "upright_or_climbing": standing or climbing against the crib rails.
- "face_covered": true if a blanket, pillow, or loose bedding covers or rests against the baby's head, face, nose, or mouth; otherwise false.
# Add to Definitions & Alert Rules in SYSTEM_PROMPT:
- "climbing_crib": true if the baby is awake and gripping, pulling up on, or climbing the crib rails/slats; otherwise false.
- Alert priority:
  1. If "climbing_crib" is true -> alert_level: "urgent", alert_type: "climbing_crib".
  2. Else if "face_covered" is true -> alert_level: "urgent", alert_type: "face_covered".
  3. Else if "posture" is "stomach" -> alert_level: "urgent", alert_type: "stomach_sleeping".
"""


def _prepare_data_url(image_input: str | bytes) -> str:
    if isinstance(image_input, str):
        raw_bytes = base64.b64decode(image_input.split(",", 1)[1] if "," in image_input else image_input)
    else:
        raw_bytes = image_input

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None and img.shape[1] > 640:
        h, w = img.shape[:2]
        resized = cv2.resize(img, (640, int(round(h * (640 / w)))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            raw_bytes = buf.tobytes()

    DEBUG_FRAME_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEBUG_FRAME_PATH.write_bytes(raw_bytes)

    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _extract_json(text: str) -> dict:
    cleaned = re.sub(r"<(?:thought|think)>.*?</(?:thought|think)>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"```(?:json)?|```", "", cleaned).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in model output: {cleaned[:160]!r}")
    return json.loads(match.group(0))


def analyze_frame(image_input: str | bytes) -> dict:
    try:
        data_url = _prepare_data_url(image_input)
        client = OpenAI(base_url=LEMONADE_BASE_URL, api_key="lemonade", timeout=60.0)

        resp = client.chat.completions.create(
            model=VISION_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Classify this crib image."},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
            temperature=0.0,
            max_tokens=160,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

        msg = resp.choices[0].message
        raw_content = (msg.content or "").strip()
        if not raw_content:
            raw_content = (getattr(msg, "reasoning_content", None) or "").strip()

        parsed = _extract_json(raw_content)

        observation = str(parsed.get("observation", "")).strip()
        sleep_state = str(parsed.get("sleep_state", "unknown")).lower().strip()
        torso_posture = str(parsed.get("torso_posture", "unknown")).lower().strip()
        head_orientation = str(parsed.get("head_orientation", "unknown")).lower().strip()
        face_covered = bool(parsed.get("face_covered", False))
        climbing_crib = (
            bool(parsed.get("climbing_crib", False))
            or torso_posture == "upright_or_climbing"
        )

        alert_level = "none"
        alert_type = "none"
        if climbing_crib:
            alert_level = "urgent"
            alert_type = "climbing_crib"
        elif face_covered or head_orientation == "facing_down":
            alert_level = "urgent"
            alert_type = "face_covered"
        elif torso_posture == "stomach":
            alert_level = "urgent"
            alert_type = "stomach_sleeping"
        elif sleep_state == "fussing_or_crying":
            alert_level = "info"
            alert_type = "baby_crying"
        elif sleep_state == "awake":
            alert_level = "info"
            alert_type = "baby_awake"

        return {
            "sleep_state": sleep_state,
            "posture": torso_posture,
            "head_orientation": head_orientation,
            "face_covered": face_covered,
            "climbing_crib": climbing_crib,
            "alert_level": alert_level,
            "alert_type": alert_type,
            "reason": observation,
        }
    except Exception as exc:
        return {
            "sleep_state": "unknown",
            "posture": "unknown",
            "head_orientation": "unknown",
            "face_covered": False,
            "climbing_crib": False,
            "alert_level": "none",
            "alert_type": "none",
            "reason": f"Analysis failed: {exc}",
        }