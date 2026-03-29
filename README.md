# Genwise Clip Organiser

A fully offline Python tool that analyses raw `.mp4` / `.mov` video footage and automatically sorts clips into 6 Instagram Reel / YouTube Shorts categories, complete with a self-contained HTML report.

---

## What it does

| Step | Detail |
|------|--------|
| **Scan** | Walks the input folder and finds all `.mp4` / `.mov` files |
| **Sample** | Reads one frame every N seconds from each clip (default: 2) |
| **Analyse** | Runs face detection (OpenCV Haar cascade), scene classification (colour heuristics), motion scoring, and brightness scoring on every sampled frame |
| **Score** | Aggregates frame scores into a single 0–10 energy score per clip |
| **Assign** | Routes each clip to the best-fit reel based on scene type, energy, file timestamp, and filename keywords |
| **Copy** | Copies (does not move) each clip into its reel subfolder |
| **Report** | Generates `report.html` — dark-themed, mobile-friendly, fully self-contained (thumbnails embedded as base64) |

### The 6 Reels

| Folder | Reel name |
|--------|-----------|
| `reel_01_arrival` | Day 1 Arrival Reel |
| `reel_02_day_in_life` | A Day in the Life |
| `reel_03_explorers` | Explorers Course Spotlight |
| `reel_04_wizards` | Wizards Course Showcase |
| `reel_05_evening` | Evening Activities Reel |
| `reel_06_graduation` | Graduation / Last Day Reel |

---

## Requirements

- **Windows 10 / 11**
- **Python 3.10 or newer** — [download from python.org](https://www.python.org/downloads/)
  - During installation, tick **"Add Python to PATH"**
- No internet connection needed after installation
- No API keys, no paid services

---

## Setup (one-time)

Open **Command Prompt** (`Win + R` → type `cmd` → Enter) and run these commands.

### 1 – Verify Python is installed

```cmd
python --version
```

You should see `Python 3.10.x` or higher. If you see an error, re-install Python and make sure "Add to PATH" is checked.

### 2 – Navigate to the project folder

```cmd
cd C:\path\to\genwise-clip-organiser
```

Replace the path with wherever you saved the project files (the folder containing `organise.py`).

### 3 – (Recommended) Create a virtual environment

```cmd
python -m venv venv
venv\Scripts\activate
```

Your prompt will change to show `(venv)` — this keeps the project's packages isolated.

### 4 – Install dependencies

```cmd
pip install -r requirements.txt
```

This installs:
- `opencv-python` — video processing, face detection, frame sampling
- `tqdm` — progress bars

Installation typically takes under 2 minutes.

---

## Running the app

### Basic usage

```cmd
python organise.py --input ./raw_footage --output ./organised
```

### With optional flags

```cmd
python organise.py --input ./raw_footage --output ./organised --sample-rate 3 --min-energy 3
```

| Argument | Description | Default |
|----------|-------------|---------|
| `--input` / `-i` | Path to the folder containing your raw `.mp4` / `.mov` files | (required) |
| `--output` / `-o` | Path where organised output will be written (created automatically) | (required) |
| `--sample-rate` | Seconds between sampled frames — higher = faster but less precise | `2` |
| `--min-energy` | Skip clips below this energy score (0–10) | `0` (keep all) |

### Example with explicit paths

```cmd
python organise.py --input "C:\Users\agnes\Videos\Genwise2026\raw" --output "C:\Users\agnes\Videos\Genwise2026\organised"
```

### What you will see

```
Genwise Clip Organiser
  Input       : C:\Users\agnes\Videos\Genwise2026\raw
  Output      : C:\Users\agnes\Videos\Genwise2026\organised
  Sample rate : every 2s

Found 42 video file(s).

Analysing clips: 100%|████████████████| 42/42 [05:12<00:00,  7.4s/clip]

Copying files: 100%|████████████████| 42/42 [00:03<00:00, 14.1clip/s]

Generating report.html ...
  Report saved to: C:\...\organised\report.html
  Skipped log : C:\...\organised\skipped_files.txt

========================================================================
  REEL                                 CLIPS      DURATION  AVG ENERGY
========================================================================
  Day 1 Arrival Reel                       5        12m 30s         5.2
  A Day in the Life                       11        28m 05s         4.8
  Explorers Course Spotlight               9        22m 15s         6.1
  Wizards Course Showcase                  8        19m 40s         3.9
  Evening Activities Reel                  6        15m 10s         6.7
  Graduation / Last Day Reel               3         7m 45s         5.0
------------------------------------------------------------------------
  TOTAL                                   42      1h 45m 25s         5.1
========================================================================

Done! Open the report at:
  C:\...\organised\report.html
```

---

## Output structure

```
organised/
├── reel_01_arrival/          ← clips copied here
├── reel_02_day_in_life/
├── reel_03_explorers/
├── reel_04_wizards/
├── reel_05_evening/
├── reel_06_graduation/
├── thumbnails/               ← one .jpg per clip (highest-energy frame)
├── report.html               ← open in any browser (fully self-contained)
└── skipped_files.txt         ← log of any files that failed or were skipped
```

Your original raw footage is **never touched** — only copies are made.

---

## Reading the HTML report

Open `organised/report.html` in any browser (double-click it in File Explorer).

- **Summary bar** at the top shows clip count, average energy, and total duration per reel, colour-coded
- **Reel sections** group clips by their assigned reel, each with its own colour accent
- **Cards** show embedded thumbnail, filename, duration, energy score (0–10 bar), scene type, face count, schedule slot, and reel assignment
- Cards are sorted **highest energy first** within each reel section
- The report is fully self-contained — thumbnails are embedded as base64, so you can move or email `report.html` alone

---

## How clips are assigned to reels

### Energy score (0–10)

```
energy = (motion × 0.4) + (brightness × 0.3) + (face_count × 0.3)
```

All three components are normalised to 0–1 before weighting.

### Scene classification

Uses colour histograms and HSV channel analysis — no neural networks, no downloads:

| Scene | Heuristic |
|-------|-----------|
| `outdoor` | High green/blue channel mean + bright frame |
| `classroom` | Low saturation, moderate brightness |
| `meal_food` | Warm/red hues, low motion |
| `activity_sport` | High motion (frame difference > 25) |
| `emotional_goodbye` | Low overall brightness |
| `transition_walking` | Moderate motion |

### Reel routing priority

1. **Filename keywords** — if the filename contains words like "arrive", "cert", "hug", etc., it routes directly
2. `emotional_goodbye` → **Graduation Reel** (always)
3. File timestamp 05:00–08:59 → **Arrival Reel**
4. File timestamp 17:00–18:59 → **Evening Activities Reel**
5. `classroom` → **Wizards Showcase**
6. `outdoor` / `activity_sport` → **Explorers Course** (boosted if energy >= 7)
7. `meal_food` / `transition_walking` → **Day in the Life**

---

## Troubleshooting

### `python` is not recognised
Re-install Python from [python.org](https://www.python.org/downloads/) and ensure **"Add Python to PATH"** is checked.

### `pip install` fails with SSL error
Run: `pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt`

### A clip shows `[WARN] Could not process`
The file may be corrupted or in an unsupported codec. Try re-encoding with VLC: `Media → Convert/Save → choose MP4`. The file will be logged in `skipped_files.txt`.

### Processing is slow
- On a typical laptop, expect ~5–10 seconds per minute of footage
- Use `--sample-rate 4` to halve the number of frames analysed (faster, slightly less precise)
- Closing other applications frees up RAM for OpenCV

---

## Uninstall / clean up

To remove the virtual environment and all installed packages:

```cmd
deactivate
rd /s /q venv
```

The `organised/` output folder and your original raw footage are unaffected.
