"""
Genwise Clip Organiser
----------------------
Sorts raw video footage into 6 Reel categories for Instagram/YouTube.

Usage:
    python organise.py --input ./raw_footage --output ./organised
    python organise.py --input ./raw_footage --output ./organised --sample-rate 3 --min-energy 3
"""

import argparse
import base64
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timedelta

import cv2
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".mp4", ".mov"}

REELS = {
    "reel_01_arrival":     "Day 1 Arrival Reel",
    "reel_02_day_in_life": "A Day in the Life",
    "reel_03_explorers":   "Explorers Course Spotlight",
    "reel_04_wizards":     "Wizards Course Showcase",
    "reel_05_evening":     "Evening Activities Reel",
    "reel_06_graduation":  "Graduation / Last Day Reel",
}

REEL_COLORS = {
    "reel_01_arrival":     "#4f8ef7",
    "reel_02_day_in_life": "#43c97e",
    "reel_03_explorers":   "#f7a94f",
    "reel_04_wizards":     "#b04ff7",
    "reel_05_evening":     "#f7504f",
    "reel_06_graduation":  "#f7e24f",
}

SCENE_TYPES = [
    "classroom",
    "outdoor",
    "meal_food",
    "activity_sport",
    "transition_walking",
    "emotional_goodbye",
    "arrival",
]

# Filename keywords → reel mapping
FILENAME_KEYWORDS = {
    "reel_01_arrival":     ["arrive", "arrival", "arriving", "bus", "drop", "bags", "first", "welcome"],
    "reel_02_day_in_life": ["morning", "breakfast", "lunch", "dinner", "snack", "routine", "daily", "dayinlife"],
    "reel_03_explorers":   ["rube", "goldberg", "stopmotion", "explorer", "chain", "junior", "finding"],
    "reel_04_wizards":     ["wizard", "ai", "aero", "architecture", "economics", "math", "ml", "model", "computer"],
    "reel_05_evening":     ["evening", "sunset", "game", "golden", "outdoor", "play", "activity"],
    "reel_06_graduation":  ["grad", "cert", "certificate", "bye", "goodbye", "hug", "final", "last", "group_photo"],
}

# Daily schedule → time_of_day labels
# (start_hour, start_minute, label)
DAILY_SCHEDULE = [
    (6, 30, "wake_up"),
    (7, 0, "breakfast"),
    (8, 45, "breakfast_end"),
    (8, 50, "bus_ride"),
    (9, 0, "classroom"),
    (11, 0, "snack_break"),
    (11, 15, "classroom"),
    (13, 0, "lunch"),
    (14, 0, "classroom"),
    (16, 0, "snack_break"),
    (17, 0, "evening_activity"),
    (18, 30, "evening_activity_end"),
    (19, 0, "dinner"),
    (20, 0, "free_time"),
]

# Must-get shot types that boost energy score
MUST_GET_SHOTS = {
    "candid_laugh", "hands_on_closeup", "group_shot",
    "transition_moment", "evening_clip", "meal_energy",
}


# ---------------------------------------------------------------------------
# Time of day from daily schedule
# ---------------------------------------------------------------------------

def infer_time_of_day(hour, minute=0):
    """Map a clock time to the daily schedule label."""
    if hour is None:
        return "unknown"
    time_val = hour * 60 + minute
    label = "free_time"
    for h, m, lbl in DAILY_SCHEDULE:
        if time_val >= h * 60 + m:
            label = lbl
        else:
            break
    return label


# ---------------------------------------------------------------------------
# Scene classification (colour histograms + brightness heuristics)
# ---------------------------------------------------------------------------

def classify_scene(frame: np.ndarray, brightness: float, motion: float) -> str:
    """
    Lightweight scene classifier using colour heuristics and HSV analysis.
    No neural networks — purely offline.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    h_mean = float(np.mean(hsv[:, :, 0]))
    s_mean = float(np.mean(hsv[:, :, 1]))
    v_mean = float(np.mean(hsv[:, :, 2]))

    b_mean = float(np.mean(frame[:, :, 0]))
    g_mean = float(np.mean(frame[:, :, 1]))
    r_mean = float(np.mean(frame[:, :, 2]))

    # High motion → activity/sport
    if motion > 25:
        return "activity_sport"

    # Green/blue dominant + bright → outdoor
    if g_mean > r_mean and g_mean > b_mean and v_mean > 100:
        return "outdoor"
    if b_mean > r_mean and b_mean > g_mean and v_mean > 90:
        return "outdoor"

    # Warm hues (red/orange) + low motion → meal/food
    if (h_mean < 20 or h_mean > 155) and r_mean > g_mean and motion < 15:
        return "meal_food"

    # Low brightness → emotional/goodbye
    if v_mean < 70:
        return "emotional_goodbye"

    # Low saturation + moderate brightness → classroom
    if s_mean < 60 and 70 <= v_mean <= 180:
        return "classroom"

    # Moderate motion → transition/walking
    if 8 < motion <= 25:
        return "transition_walking"

    return "classroom"


# ---------------------------------------------------------------------------
# Filename keyword matching
# ---------------------------------------------------------------------------

def reel_from_filename(filename: str):
    """Check filename against keyword lists. Returns reel key or None."""
    name_lower = filename.lower().replace("-", "_").replace(" ", "_")
    for reel_key, keywords in FILENAME_KEYWORDS.items():
        for kw in keywords:
            if kw in name_lower:
                return reel_key
    return None


# ---------------------------------------------------------------------------
# Reel assignment logic
# ---------------------------------------------------------------------------

def assign_reel(scene_type: str, energy: float, hour, filename: str) -> str:
    """
    Assign a clip to one of the 6 reels based on:
    - filename keywords (highest priority if matched)
    - scene_type (most common scene across sampled frames)
    - energy_score (0-10)
    - hour of day from file metadata
    """
    # 1. Filename keywords take priority
    kw_reel = reel_from_filename(filename)
    if kw_reel:
        return kw_reel

    # 2. Emotional goodbye → graduation
    if scene_type == "emotional_goodbye":
        return "reel_06_graduation"

    # 3. Time-based routing
    if hour is not None:
        # Early morning before classes → arrival
        if 5 <= hour < 9:
            return "reel_01_arrival"
        # Evening activities (5pm-6:30pm)
        if 17 <= hour < 19:
            return "reel_05_evening"
        # Dinner time
        if 19 <= hour < 20:
            return "reel_02_day_in_life"
        # Late evening
        if hour >= 20:
            return "reel_05_evening"

    # 4. Scene-based routing
    scene_reel_map = {
        "classroom":          "reel_04_wizards",
        "outdoor":            "reel_03_explorers",
        "meal_food":          "reel_02_day_in_life",
        "activity_sport":     "reel_03_explorers",
        "transition_walking": "reel_02_day_in_life",
        "arrival":            "reel_01_arrival",
    }
    reel = scene_reel_map.get(scene_type, "reel_02_day_in_life")

    # High-energy outdoor → Explorers
    if energy >= 7 and scene_type in ("outdoor", "activity_sport"):
        reel = "reel_03_explorers"

    # Low-energy indoor → Wizards (workshop footage)
    if energy <= 4 and scene_type == "classroom":
        reel = "reel_04_wizards"

    return reel


# ---------------------------------------------------------------------------
# Per-clip analysis
# ---------------------------------------------------------------------------

def analyse_clip(
    video_path: str,
    thumbnail_dir: str,
    cascade: cv2.CascadeClassifier,
    sample_rate: int = 2,
) -> dict:
    """
    Sample frames every sample_rate seconds from the clip.
    Returns a dict of analysis results, or None on failure.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 0

    if duration_sec <= 0:
        cap.release()
        return None

    sample_step = max(1, int(fps * sample_rate))

    face_counts = []
    brightness_scores = []
    motion_scores = []
    scene_votes = []

    prev_gray = None
    best_energy = -1
    best_frame = None

    frame_idx = 0
    while frame_idx < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        # Brightness
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        brightness_scores.append(brightness)

        # Motion (frame diff)
        if prev_gray is not None:
            diff = cv2.absdiff(prev_gray, gray)
            motion = float(np.mean(diff))
        else:
            motion = 0.0
        motion_scores.append(motion)
        prev_gray = gray

        # Face detection (on half-size for speed)
        small = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5)
        faces = cascade.detectMultiScale(
            small, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20),
        )
        face_count = len(faces) if isinstance(faces, np.ndarray) else 0
        face_counts.append(face_count)

        # Scene classification
        scene = classify_scene(frame, brightness, motion)
        scene_votes.append(scene)

        # Track best frame (highest per-frame energy)
        frame_energy = (
            (motion / 50.0) * 4
            + (brightness / 255.0) * 3
            + min(face_count, 5) / 5.0 * 3
        )
        if frame_energy > best_energy:
            best_energy = frame_energy
            best_frame = frame.copy()

        frame_idx += sample_step

    cap.release()

    if not face_counts:
        return None

    # Aggregate
    avg_faces = float(np.mean(face_counts))
    avg_brightness = float(np.mean(brightness_scores))
    avg_motion = float(np.mean(motion_scores))

    # Energy score 0-10
    motion_norm = min(avg_motion / 50.0, 1.0)
    bright_norm = avg_brightness / 255.0
    face_norm = min(avg_faces / 5.0, 1.0)
    energy_score = round(motion_norm * 4 + bright_norm * 3 + face_norm * 3, 2)

    # Most common scene
    scene_counter = Counter(scene_votes)
    scene_type = scene_counter.most_common(1)[0][0] if scene_votes else "classroom"

    # Save thumbnail
    clip_name = os.path.splitext(os.path.basename(video_path))[0]
    thumb_path = os.path.join(thumbnail_dir, clip_name + "_thumb.jpg")
    if best_frame is not None:
        cv2.imwrite(thumb_path, best_frame)

    # File modification time → hour and minute
    try:
        mtime = os.path.getmtime(video_path)
        dt = datetime.fromtimestamp(mtime)
        hour = dt.hour
        minute = dt.minute
    except Exception:
        hour = None
        minute = 0

    time_of_day = infer_time_of_day(hour, minute)

    return {
        "filename": os.path.basename(video_path),
        "path": video_path,
        "duration_sec": round(duration_sec, 1),
        "face_count": round(avg_faces, 2),
        "energy_score": energy_score,
        "scene_type": scene_type,
        "hour": hour,
        "time_of_day": time_of_day,
        "thumbnail": thumb_path,
    }


# ---------------------------------------------------------------------------
# HTML report generation (fully self-contained with base64 thumbnails)
# ---------------------------------------------------------------------------

def _duration_str(seconds: float) -> str:
    td = timedelta(seconds=int(seconds))
    h, rem = divmod(td.seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def _img_to_base64(path: str) -> str:
    """Read an image file and return a base64 data URI."""
    if not path or not os.path.exists(path):
        return ""
    try:
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode("ascii")
        return f"data:image/jpeg;base64,{data}"
    except Exception:
        return ""


def generate_report(clips: list, output_dir: str) -> str:
    """Produce a fully self-contained report.html with all CSS and thumbnails
    embedded as base64 so it works when opened from any Windows folder."""

    # Reel summary
    reel_counts = {k: 0 for k in REELS}
    reel_durations = {k: 0.0 for k in REELS}
    reel_energies = {k: [] for k in REELS}
    for c in clips:
        reel_counts[c["best_reel"]] += 1
        reel_durations[c["best_reel"]] += c["duration_sec"]
        reel_energies[c["best_reel"]].append(c["energy_score"])

    # Summary bar
    summary_items = []
    for reel_key, reel_name in REELS.items():
        color = REEL_COLORS[reel_key]
        count = reel_counts[reel_key]
        dur = _duration_str(reel_durations[reel_key])
        avg_e = (
            f"{sum(reel_energies[reel_key]) / len(reel_energies[reel_key]):.1f}"
            if reel_energies[reel_key] else "–"
        )
        summary_items.append(
            f'<div class="summary-chip" style="border-left:4px solid {color}">'
            f'<span class="chip-name">{reel_name}</span>'
            f'<span class="chip-count">{count} clips &middot; avg energy {avg_e}</span>'
            f'<span class="chip-dur">{dur}</span>'
            f'</div>'
        )
    summary_html = "\n".join(summary_items)

    # Build reel sections with cards sorted by energy descending
    reel_sections = []
    for reel_key, reel_name in REELS.items():
        color = REEL_COLORS[reel_key]
        reel_clips = sorted(
            [c for c in clips if c["best_reel"] == reel_key],
            key=lambda x: x["energy_score"],
            reverse=True,
        )
        if not reel_clips:
            continue

        cards = []
        for c in reel_clips:
            # Thumbnail as base64
            b64 = _img_to_base64(c.get("thumbnail", ""))
            if b64:
                thumb_html = f'<img class="thumb" src="{b64}" alt="thumbnail">'
            else:
                thumb_html = '<div class="thumb-placeholder">No thumbnail</div>'

            energy_bar_width = int(c["energy_score"] * 10)
            duration_display = _duration_str(c["duration_sec"])
            hour_display = f"{c['hour']:02d}:00" if c.get("hour") is not None else "unknown"
            tod = c.get("time_of_day", "unknown").replace("_", " ").title()

            cards.append(f"""
            <div class="card" style="border-top:3px solid {color}">
                {thumb_html}
                <div class="card-body">
                    <div class="card-title">{c['filename']}</div>
                    <div class="reel-badge" style="background:{color}22;color:{color};border:1px solid {color}">{reel_name}</div>
                    <div class="meta-row"><span class="meta-label">Duration</span><span class="meta-value">{duration_display}</span></div>
                    <div class="meta-row"><span class="meta-label">Scene</span><span class="meta-value">{c['scene_type'].replace('_', ' ').title()}</span></div>
                    <div class="meta-row"><span class="meta-label">Faces (avg)</span><span class="meta-value">{c['face_count']:.1f}</span></div>
                    <div class="meta-row"><span class="meta-label">File time</span><span class="meta-value">{hour_display}</span></div>
                    <div class="meta-row"><span class="meta-label">Schedule slot</span><span class="meta-value">{tod}</span></div>
                    <div class="energy-row">
                        <span class="meta-label">Energy</span>
                        <span class="energy-score">{c['energy_score']:.1f}/10</span>
                    </div>
                    <div class="energy-bar-bg">
                        <div class="energy-bar-fill" style="width:{energy_bar_width}%;background:{color}"></div>
                    </div>
                </div>
            </div>""")

        cards_html = "\n".join(cards)
        reel_sections.append(f"""
        <div class="reel-section">
            <h2 class="reel-heading" style="border-left:4px solid {color};padding-left:12px">{reel_name} <span class="reel-count">({len(reel_clips)} clips)</span></h2>
            <div class="grid">{cards_html}</div>
        </div>""")

    sections_html = "\n".join(reel_sections)

    total_clips = len(clips)
    total_dur = _duration_str(sum(c["duration_sec"] for c in clips))
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Genwise Clip Organiser &ndash; Report</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #0f1117;
    color: #e2e8f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    min-height: 100vh;
    padding: 16px;
  }}
  h1 {{
    font-size: 1.6rem;
    font-weight: 700;
    color: #fff;
    margin-bottom: 4px;
  }}
  .subtitle {{
    color: #94a3b8;
    font-size: 0.85rem;
    margin-bottom: 20px;
  }}
  .summary-bar {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 32px;
  }}
  .summary-chip {{
    background: #1e2232;
    border-radius: 8px;
    padding: 10px 14px;
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 160px;
    flex: 1;
  }}
  .chip-name {{ font-size: 0.78rem; font-weight: 600; color: #cbd5e1; }}
  .chip-count {{ font-size: 0.95rem; font-weight: 700; color: #fff; }}
  .chip-dur {{ font-size: 0.75rem; color: #64748b; }}
  .reel-section {{ margin-bottom: 36px; }}
  .reel-heading {{
    font-size: 1.15rem;
    font-weight: 700;
    color: #fff;
    margin-bottom: 14px;
  }}
  .reel-count {{ font-size: 0.8rem; font-weight: 400; color: #64748b; }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
    gap: 16px;
  }}
  .card {{
    background: #1a1f2e;
    border-radius: 10px;
    overflow: hidden;
    transition: transform 0.15s;
  }}
  .card:hover {{ transform: translateY(-2px); }}
  .thumb {{
    width: 100%;
    height: 155px;
    object-fit: cover;
    display: block;
    background: #0f1117;
  }}
  .thumb-placeholder {{
    width: 100%;
    height: 155px;
    background: #252b3b;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #4a5568;
    font-size: 0.8rem;
  }}
  .card-body {{ padding: 12px; }}
  .card-title {{
    font-size: 0.82rem;
    font-weight: 600;
    color: #e2e8f0;
    margin-bottom: 8px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .reel-badge {{
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 600;
    border-radius: 4px;
    padding: 2px 7px;
    margin-bottom: 8px;
  }}
  .meta-row {{
    display: flex;
    justify-content: space-between;
    margin-bottom: 4px;
  }}
  .meta-label {{ font-size: 0.72rem; color: #64748b; }}
  .meta-value {{ font-size: 0.72rem; color: #cbd5e1; }}
  .energy-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 8px;
    margin-bottom: 4px;
  }}
  .energy-score {{
    font-size: 0.85rem;
    font-weight: 700;
    color: #fff;
  }}
  .energy-bar-bg {{
    height: 5px;
    background: #2d3447;
    border-radius: 3px;
    overflow: hidden;
  }}
  .energy-bar-fill {{
    height: 100%;
    border-radius: 3px;
    transition: width 0.3s;
  }}
  footer {{
    margin-top: 40px;
    text-align: center;
    color: #374151;
    font-size: 0.75rem;
  }}
  @media (max-width: 480px) {{
    .summary-chip {{ min-width: 140px; }}
    .grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<h1>Genwise Clip Organiser</h1>
<p class="subtitle">
  {total_clips} clips analysed &middot; {total_dur} total footage &middot; Generated {generated_at}
</p>

<div class="summary-bar">
{summary_html}
</div>

{sections_html}

<footer>Genwise Clip Organiser &middot; Fully offline, no API keys</footer>
</body>
</html>
"""
    report_path = os.path.join(output_dir, "report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    return report_path


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def build_output_dirs(output_dir: str) -> dict:
    """Create all output subdirectories; return mapping of reel_key -> path."""
    dirs = {}
    for reel_key in REELS:
        reel_path = os.path.join(output_dir, reel_key)
        os.makedirs(reel_path, exist_ok=True)
        dirs[reel_key] = reel_path

    thumb_dir = os.path.join(output_dir, "thumbnails")
    os.makedirs(thumb_dir, exist_ok=True)
    dirs["thumbnails"] = thumb_dir

    return dirs


def find_videos(input_dir: str) -> list:
    videos = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS:
                videos.append(os.path.join(root, f))
    return sorted(videos)


def load_cascade() -> cv2.CascadeClassifier:
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if not os.path.exists(cascade_path):
        print(f"[ERROR] Haar cascade not found at: {cascade_path}")
        print("Make sure opencv-python is installed correctly.")
        sys.exit(1)
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        print("[ERROR] Failed to load Haar cascade classifier.")
        sys.exit(1)
    return cascade


def print_summary_table(clips: list) -> None:
    """Print a terminal summary table: clip count, total duration, avg energy per reel."""
    print("\n" + "=" * 72)
    print(f"  {'REEL':<35} {'CLIPS':>6}  {'DURATION':>12}  {'AVG ENERGY':>10}")
    print("=" * 72)

    reel_counts = {k: 0 for k in REELS}
    reel_durations = {k: 0.0 for k in REELS}
    reel_energies = {k: [] for k in REELS}
    for c in clips:
        reel_counts[c["best_reel"]] += 1
        reel_durations[c["best_reel"]] += c["duration_sec"]
        reel_energies[c["best_reel"]].append(c["energy_score"])

    for reel_key, reel_name in REELS.items():
        count = reel_counts[reel_key]
        dur = _duration_str(reel_durations[reel_key])
        avg_e = (
            f"{sum(reel_energies[reel_key]) / len(reel_energies[reel_key]):.1f}"
            if reel_energies[reel_key] else "–"
        )
        print(f"  {reel_name:<35} {count:>6}  {dur:>12}  {avg_e:>10}")

    print("-" * 72)
    total = len(clips)
    total_dur = _duration_str(sum(c["duration_sec"] for c in clips))
    avg_all = f"{sum(c['energy_score'] for c in clips) / len(clips):.1f}" if clips else "–"
    print(f"  {'TOTAL':<35} {total:>6}  {total_dur:>12}  {avg_all:>10}")
    print("=" * 72 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Genwise Clip Organiser – sort raw footage into Reel folders."
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to folder containing raw .mp4 / .mov files",
    )
    parser.add_argument(
        "--output", "-o", required=True,
        help="Path to output organised folder (will be created if absent)",
    )
    parser.add_argument(
        "--sample-rate", type=int, default=2,
        help="Seconds between sampled frames (default: 2)",
    )
    parser.add_argument(
        "--min-energy", type=float, default=0,
        help="Skip clips below this energy score (default: 0 = keep all)",
    )
    args = parser.parse_args()

    input_dir = os.path.abspath(args.input)
    output_dir = os.path.abspath(args.output)
    sample_rate = args.sample_rate
    min_energy = args.min_energy

    if not os.path.isdir(input_dir):
        print(f"[ERROR] Input folder not found: {input_dir}")
        sys.exit(1)

    print(f"\nGenwise Clip Organiser")
    print(f"  Input       : {input_dir}")
    print(f"  Output      : {output_dir}")
    print(f"  Sample rate : every {sample_rate}s")
    if min_energy > 0:
        print(f"  Min energy  : {min_energy}")
    print()

    # Locate videos
    videos = find_videos(input_dir)
    if not videos:
        print("[ERROR] No .mp4 or .mov files found in the input folder.")
        sys.exit(1)
    print(f"Found {len(videos)} video file(s).\n")

    # Build output structure
    dirs = build_output_dirs(output_dir)

    # Load face detector
    cascade = load_cascade()

    # Analyse each clip
    clips = []
    failed = []
    skipped_low_energy = []

    for video_path in tqdm(videos, desc="Analysing clips", unit="clip"):
        try:
            result = analyse_clip(video_path, dirs["thumbnails"], cascade, sample_rate)
        except Exception as e:
            failed.append((video_path, str(e)))
            tqdm.write(f"  [WARN] Error processing {os.path.basename(video_path)}: {e}")
            continue

        if result is None:
            failed.append((video_path, "Could not read video or no frames extracted"))
            tqdm.write(f"  [WARN] Could not process: {os.path.basename(video_path)}")
            continue

        # Min energy filter
        if result["energy_score"] < min_energy:
            skipped_low_energy.append(result["filename"])
            tqdm.write(f"  [SKIP] {result['filename']} (energy {result['energy_score']:.1f} < {min_energy})")
            continue

        # Assign reel
        result["best_reel"] = assign_reel(
            result["scene_type"],
            result["energy_score"],
            result.get("hour"),
            result["filename"],
        )

        clips.append(result)

    if not clips:
        print("\n[ERROR] No clips could be processed. Check your video files.")
        sys.exit(1)

    # Copy clips into reel folders
    print("\nCopying clips into reel folders...")
    for clip in tqdm(clips, desc="Copying files", unit="clip"):
        dest_dir = dirs[clip["best_reel"]]
        dest_path = os.path.join(dest_dir, clip["filename"])
        if not os.path.exists(dest_path):
            shutil.copy2(clip["path"], dest_path)
        else:
            base, ext = os.path.splitext(clip["filename"])
            dest_path = os.path.join(dest_dir, f"{base}_dup{ext}")
            shutil.copy2(clip["path"], dest_path)

    # Generate HTML report
    print("\nGenerating report.html ...")
    report_path = generate_report(clips, output_dir)
    print(f"  Report saved to: {report_path}")

    # Write skipped_files.txt
    skipped_path = os.path.join(output_dir, "skipped_files.txt")
    with open(skipped_path, "w", encoding="utf-8") as f:
        if failed:
            f.write("=== FILES THAT FAILED TO PROCESS ===\n\n")
            for path, reason in failed:
                f.write(f"{os.path.basename(path)}\n  Reason: {reason}\n\n")
        if skipped_low_energy:
            f.write(f"=== SKIPPED (energy < {min_energy}) ===\n\n")
            for name in skipped_low_energy:
                f.write(f"{name}\n")
        if not failed and not skipped_low_energy:
            f.write("No files were skipped.\n")
    print(f"  Skipped log : {skipped_path}")

    # Terminal summary table
    print_summary_table(clips)

    if failed:
        print(f"[WARN] {len(failed)} file(s) could not be processed (see skipped_files.txt)")
    if skipped_low_energy:
        print(f"[INFO] {len(skipped_low_energy)} clip(s) skipped due to low energy score")

    print(f"\nDone! Open the report at:\n  {report_path}\n")


if __name__ == "__main__":
    main()
