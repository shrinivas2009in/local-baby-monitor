from pathlib import Path
import cv2
import numpy as np

# Update filenames here if yours are named differently (e.g. sample.jpg)
IMAGES = {
    "back": "Capture_1.jpg",
    "stomach": "Capture_5.jpg",
    "blanket": "Capture_3.jpg",
    "climbing": "Capture_4.jpg",
}

# Exact 120-second sequence (20s per segment)
SEQUENCE = [
    ("back", 20),
    ("stomach", 60),
    ("back", 15),
    #("blanket", 35),
    #("back", 35),
    #("climbing", 35),
]

OUTPUT_PATH = "demo_crib.mp4"
WIDTH, HEIGHT = 640, 480
FPS = 10


def load_image(path_str: str) -> np.ndarray:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Missing image: {path_str}")
    img = cv2.imread(str(path))
    if img is None:
        # Fallback via Pillow in case browser saved a WebP file with .jpg extension
        from PIL import Image
        img = cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    return cv2.resize(img, (WIDTH, HEIGHT))


def apply_camera_realism(frame: np.ndarray, frame_idx: int) -> np.ndarray:
    # 1. Subtle breathing / micro-motion crop (1% oscillation)
    phase = np.sin(2 * np.pi * frame_idx / (FPS * 4.0))
    margin_x = int(4 + 3 * phase)
    margin_y = int(3 + 2 * phase)
    cropped = frame[margin_y : HEIGHT - margin_y, margin_x : WIDTH - margin_x]
    out = cv2.resize(cropped, (WIDTH, HEIGHT))

    # 2. Light IR camera sensor grain
    rng = np.random.default_rng(frame_idx)
    noise = rng.normal(0, 2.2, out.shape).astype(np.int16)
    out = np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 3. Nursery camera OSD (top-left REC + top-right elapsed timer)
    sec_total = frame_idx // FPS
    mins, secs = divmod(sec_total, 60)
    timestamp_str = f"NURSERY CAM 01   00:{mins:02d}:{secs:02d}"

    cv2.rectangle(out, (10, 10), (315, 36), (15, 23, 42), -1)
    if (frame_idx // (FPS // 2)) % 2 == 0:
        cv2.circle(out, (24, 23), 5, (0, 0, 255), -1)
    cv2.putText(
        out,
        timestamp_str,
        (38, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return out


def main() -> None:
    loaded = {key: load_image(fname) for key, fname in IMAGES.items()}
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, FPS, (WIDTH, HEIGHT))

    # Build timeline of base frames with 0.5s cross-fades between state changes
    fade_frames = FPS // 2
    base_frames: list[np.ndarray] = []

    for seg_idx, (state, duration_sec) in enumerate(SEQUENCE):
        curr_img = loaded[state]
        prev_img = loaded[SEQUENCE[seg_idx - 1][0]] if seg_idx > 0 else curr_img
        num_frames = duration_sec * FPS

        for f in range(num_frames):
            if seg_idx > 0 and f < fade_frames:
                alpha = (f + 1) / fade_frames
                blended = cv2.addWeighted(curr_img, alpha, prev_img, 1.0 - alpha, 0)
                base_frames.append(blended)
            else:
                base_frames.append(curr_img)

    for idx, base in enumerate(base_frames):
        writer.write(apply_camera_realism(base, idx))

    writer.release()
    print(f"✓ Generated {OUTPUT_PATH} ({len(base_frames) / FPS:.0f}s, {len(base_frames)} frames)")


if __name__ == "__main__":
    main()