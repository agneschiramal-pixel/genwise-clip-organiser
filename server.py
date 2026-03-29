"""
Genwise Clip Organiser — Mobile Upload Server
Run: python server.py
Then open http://<your-laptop-ip>:5000 on your phone (same WiFi)
"""

import os
import subprocess
import threading
import time
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "raw_footage")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "organised")
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".MP4", ".MOV"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

processing_status = {"running": False, "message": "Idle", "last_run": None}

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Genwise Clip Uploader</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      background: #0f0f0f;
      color: #f0f0f0;
      min-height: 100vh;
      padding: 24px 16px;
    }
    h1 {
      font-size: 22px;
      font-weight: 700;
      margin-bottom: 4px;
      color: #ffffff;
    }
    .subtitle {
      font-size: 13px;
      color: #888;
      margin-bottom: 28px;
    }
    .card {
      background: #1a1a1a;
      border-radius: 16px;
      padding: 20px;
      margin-bottom: 16px;
      border: 1px solid #2a2a2a;
    }
    .card h2 {
      font-size: 15px;
      font-weight: 600;
      margin-bottom: 14px;
      color: #ccc;
    }
    input[type="file"] {
      display: none;
    }
    .file-label {
      display: block;
      background: #2a2a2a;
      border: 2px dashed #444;
      border-radius: 12px;
      padding: 28px 16px;
      text-align: center;
      cursor: pointer;
      transition: border-color 0.2s;
      margin-bottom: 14px;
    }
    .file-label:hover, .file-label.active {
      border-color: #f97316;
    }
    .file-label .icon { font-size: 36px; margin-bottom: 8px; }
    .file-label .hint { font-size: 13px; color: #888; margin-top: 4px; }
    #file-name {
      font-size: 13px;
      color: #f97316;
      margin-bottom: 14px;
      min-height: 18px;
      text-align: center;
    }
    button {
      width: 100%;
      padding: 14px;
      border-radius: 12px;
      border: none;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      transition: opacity 0.2s;
    }
    button:disabled { opacity: 0.4; cursor: not-allowed; }
    .btn-upload { background: #f97316; color: #000; }
    .btn-process { background: #22c55e; color: #000; margin-top: 10px; }
    .btn-report  { background: #3b82f6; color: #fff; margin-top: 10px; }
    #progress-bar-wrap {
      background: #2a2a2a;
      border-radius: 8px;
      height: 8px;
      margin-top: 14px;
      display: none;
    }
    #progress-bar {
      height: 8px;
      border-radius: 8px;
      background: #f97316;
      width: 0%;
      transition: width 0.3s;
    }
    #upload-status {
      font-size: 13px;
      color: #888;
      margin-top: 10px;
      text-align: center;
      min-height: 18px;
    }
    #process-status {
      font-size: 13px;
      margin-top: 10px;
      text-align: center;
      min-height: 18px;
    }
    .status-idle    { color: #888; }
    .status-running { color: #f97316; }
    .status-done    { color: #22c55e; }
    .status-error   { color: #ef4444; }
    .uploaded-list {
      list-style: none;
      margin-top: 10px;
    }
    .uploaded-list li {
      font-size: 12px;
      color: #22c55e;
      padding: 4px 0;
      border-bottom: 1px solid #2a2a2a;
    }
    .uploaded-list li:last-child { border-bottom: none; }
  </style>
</head>
<body>
  <h1>🎬 Genwise Uploader</h1>
  <p class="subtitle">Upload clips from your phone · Same WiFi required</p>

  <!-- UPLOAD CARD -->
  <div class="card">
    <h2>1. Upload Clips</h2>
    <label class="file-label" for="video-input" id="drop-label">
      <div class="icon">📁</div>
      <div>Tap to choose video(s)</div>
      <div class="hint">MP4 or MOV · Multiple files OK</div>
    </label>
    <input type="file" id="video-input" accept="video/mp4,video/quicktime,.mp4,.mov" multiple />
    <div id="file-name">No files selected</div>
    <div id="progress-bar-wrap"><div id="progress-bar"></div></div>
    <div id="upload-status"></div>
    <button class="btn-upload" id="upload-btn" disabled onclick="uploadFiles()">Upload to Laptop</button>
    <ul class="uploaded-list" id="uploaded-list"></ul>
  </div>

  <!-- PROCESS CARD -->
  <div class="card">
    <h2>2. Analyse &amp; Sort Clips</h2>
    <p style="font-size:13px;color:#888;margin-bottom:12px;">
      Runs the organiser on all uploaded clips and sorts them into reel folders.
    </p>
    <button class="btn-process" id="process-btn" onclick="runProcess()">Analyse &amp; Sort Now</button>
    <div id="process-status" class="status-idle">—</div>
  </div>

  <!-- REPORT CARD -->
  <div class="card">
    <h2>3. View Report</h2>
    <p style="font-size:13px;color:#888;margin-bottom:12px;">
      Open the latest report on your laptop browser, or tap below to view it here.
    </p>
    <button class="btn-report" onclick="window.open('/report', '_blank')">Open Report</button>
  </div>

  <script>
    const input = document.getElementById('video-input');
    const uploadBtn = document.getElementById('upload-btn');
    const fileNameEl = document.getElementById('file-name');
    const uploadStatus = document.getElementById('upload-status');
    const progressWrap = document.getElementById('progress-bar-wrap');
    const progressBar = document.getElementById('progress-bar');
    const uploadedList = document.getElementById('uploaded-list');

    input.addEventListener('change', () => {
      if (input.files.length > 0) {
        const names = Array.from(input.files).map(f => f.name).join(', ');
        fileNameEl.textContent = input.files.length + ' file(s): ' + names;
        uploadBtn.disabled = false;
      } else {
        fileNameEl.textContent = 'No files selected';
        uploadBtn.disabled = true;
      }
    });

    async function uploadFiles() {
      const files = input.files;
      if (!files.length) return;
      uploadBtn.disabled = true;
      progressWrap.style.display = 'block';
      progressBar.style.width = '0%';

      for (let i = 0; i < files.length; i++) {
        const file = files[i];
        uploadStatus.textContent = 'Uploading ' + (i+1) + '/' + files.length + ': ' + file.name;
        const formData = new FormData();
        formData.append('file', file);
        try {
          const res = await fetch('/upload', { method: 'POST', body: formData });
          const data = await res.json();
          if (data.ok) {
            const li = document.createElement('li');
            li.textContent = '✓ ' + file.name;
            uploadedList.appendChild(li);
          } else {
            uploadStatus.textContent = 'Error: ' + data.error;
          }
        } catch(e) {
          uploadStatus.textContent = 'Upload failed: ' + e.message;
        }
        progressBar.style.width = ((i+1)/files.length*100) + '%';
      }
      uploadStatus.textContent = 'All uploads complete!';
      uploadBtn.disabled = false;
    }

    async function runProcess() {
      const btn = document.getElementById('process-btn');
      const statusEl = document.getElementById('process-status');
      btn.disabled = true;
      statusEl.className = 'status-running';
      statusEl.textContent = 'Starting analysis...';

      try {
        await fetch('/process', { method: 'POST' });
      } catch(e) {}

      const poll = setInterval(async () => {
        try {
          const res = await fetch('/status');
          const data = await res.json();
          if (data.running) {
            statusEl.textContent = data.message;
          } else {
            clearInterval(poll);
            btn.disabled = false;
            if (data.message.startsWith('Error')) {
              statusEl.className = 'status-error';
            } else {
              statusEl.className = 'status-done';
            }
            statusEl.textContent = data.message;
          }
        } catch(e) {}
      }, 1500);
    }
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file in request"})
    f = request.files["file"]
    if not f.filename:
        return jsonify({"ok": False, "error": "Empty filename"})
    ext = os.path.splitext(f.filename)[1]
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"ok": False, "error": f"Unsupported file type: {ext}"})
    save_path = os.path.join(UPLOAD_FOLDER, f.filename)
    f.save(save_path)
    return jsonify({"ok": True, "filename": f.filename})


def _run_organiser():
    processing_status["running"] = True
    processing_status["message"] = "Analysing clips..."
    try:
        script = os.path.join(BASE_DIR, "organise.py")
        result = subprocess.run(
            ["python", script, "--input", UPLOAD_FOLDER, "--output", OUTPUT_FOLDER],
            capture_output=True,
            text=True,
            cwd=BASE_DIR,
        )
        if result.returncode == 0:
            processing_status["message"] = "Done! Report is ready."
        else:
            err = result.stderr.strip().split("\n")[-1] if result.stderr else "Unknown error"
            processing_status["message"] = f"Error: {err}"
    except Exception as e:
        processing_status["message"] = f"Error: {str(e)}"
    finally:
        processing_status["running"] = False
        processing_status["last_run"] = time.strftime("%H:%M:%S")


@app.route("/process", methods=["POST"])
def process():
    if processing_status["running"]:
        return jsonify({"ok": False, "error": "Already running"})
    thread = threading.Thread(target=_run_organiser, daemon=True)
    thread.start()
    return jsonify({"ok": True})


@app.route("/status")
def status():
    return jsonify(processing_status)


@app.route("/report")
def report():
    report_path = os.path.join(OUTPUT_FOLDER, "report.html")
    if not os.path.exists(report_path):
        return "<h2 style='font-family:sans-serif;padding:40px;color:#888'>No report yet. Upload clips and run analysis first.</h2>"
    with open(report_path, "r", encoding="utf-8") as fh:
        return fh.read()


if __name__ == "__main__":
    import socket
    hostname = socket.gethostname()
    try:
        local_ip = socket.gethostbyname(hostname)
    except Exception:
        local_ip = "127.0.0.1"

    print("=" * 55)
    print("  Genwise Clip Uploader — Mobile Web Server")
    print("=" * 55)
    print(f"  Open this on your phone (same WiFi):")
    print(f"  http://{local_ip}:5000")
    print("=" * 55)
    print("  Press Ctrl+C to stop the server")
    print()
    app.run(host="0.0.0.0", port=5000, debug=False)
