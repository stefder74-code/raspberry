#!/usr/bin/env python3
import io
import os
import time
import glob
import subprocess
import threading
from datetime import datetime

from flask import Flask, Response, request, send_from_directory, jsonify, render_template_string

from picamera2 import Picamera2
from picamera2.encoders import H264Encoder
from picamera2.outputs import FileOutput
from libcamera import Transform
from PIL import Image, ImageDraw
import numpy as np

# ---------- App & Camera ----------
app = Flask(__name__)
picam2 = Picamera2()

# Réglages par défaut
VIDEO_SIZE_DEFAULT = (1920, 1080)   # aperçu 1080p
STILL_SIZE = (4056, 3040)           # IMX477 ~12MP
HFLIP = False
VFLIP = False
current_size = VIDEO_SIZE_DEFAULT

# Détection de mouvement
MOTION_ENABLED = False
MOTION_SENS = 8.0          # seuil moyen d'écart [0..255]
MOTION_COOLDOWN = 5.0      # secondes mini entre captures
MOTION_FULLRES = False     # False=rapide, True=12MP

# ROI (fractions 0..1)
ROI = {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
SHOW_ROI = False

# WB presets (gains R,B approximatifs – à affiner selon ton éclairage)
WB_PRESETS = {
    "daylight":       (1.70, 1.50),  # jour
    "cloudy":         (1.60, 1.40),  # nuageux
    "fluorescent":    (1.65, 1.75),  # fluo blanc froid
    "tungsten":       (1.20, 2.00),  # ampoule chaude
    "led_warm":       (1.35, 1.85),  # LED chaud
    "led_cool":       (1.75, 1.45),  # LED froid
}

# État interne
latest_jpeg = None               # bytes JPEG pour stream
latest_frame_small = None        # 320x180 grayscale pour motion
frame_cond = threading.Condition()
grabber_pause = threading.Event()
last_motion_ts = 0.0
MOTION_LAST_SCORE = 0.0

video_lock = threading.Lock()
video_recording = {"active": False, "path": None}

# ---- Captures (stockage sur serveur monté) ----
FILES_DIR = "/mnt/captures"
if not os.path.ismount(FILES_DIR):
    print(f"[AVERTISSEMENT] {FILES_DIR} n'est pas monté ! Les captures échoueront.")
# test d'écriture (non bloquant)
try:
    os.makedirs(FILES_DIR, exist_ok=True)
    p = os.path.join(FILES_DIR, ".write_test")
    with open(p, "w") as f:
        f.write("ok")
    os.remove(p)
except Exception as e:
    print(f"[ERREUR] Impossible d'écrire dans {FILES_DIR}: {e}")

def dated_path(filename: str) -> str:
    """Chemin dans /mnt/captures/YYYY-MM-DD/filename"""
    today = datetime.now().strftime("%Y-%m-%d")
    daydir = os.path.join(FILES_DIR, today)
    os.makedirs(daydir, exist_ok=True)
    return os.path.join(daydir, filename)

def make_video_config(size):
    return picam2.create_video_configuration(
        main={"size": size, "format": "RGB888"},
        controls={"FrameRate": 30},
        transform=Transform(hflip=HFLIP, vflip=VFLIP),
    )

def make_still_config():
    return picam2.create_still_configuration(
        main={"size": STILL_SIZE},
        transform=Transform(hflip=HFLIP, vflip=VFLIP),
        buffer_count=1,
    )

def start_stream(size=None):
    """Configure et démarre la caméra pour l’aperçu live."""
    global current_size
    if size is None:
        size = current_size
    current_size = size
    try:
        try: picam2.stop_encoder()
        except Exception: pass
        try: picam2.stop()
        except Exception: pass
        picam2.configure(make_video_config(size))
        picam2.start()
    except Exception as e:
        print("Erreur start_stream:", e)
        raise

def capture_quick(path):
    """Capture une image au format d’aperçu."""
    picam2.capture_file(path)

def capture_fullres(path):
    """Capture 12MP (switch de mode), puis retour à l’aperçu."""
    cfg = make_still_config()
    picam2.switch_mode_and_capture_file(cfg, path)
    start_stream()

# ---------- Threads: grabber & motion ----------
def frame_grabber():
    """Capture en continu les frames pour MJPEG + détection mouvement."""
    global latest_jpeg, latest_frame_small
    while True:
        if grabber_pause.is_set():
            time.sleep(0.02); continue

        frame = picam2.capture_array()  # RGB888

        # petite image grayscale pour motion
        img_small = Image.fromarray(frame).resize((320, 180)).convert("L")
        small = np.asarray(img_small, dtype=np.uint8)

        # overlay ROI
        img_full = Image.fromarray(frame)
        if SHOW_ROI:
            draw = ImageDraw.Draw(img_full)
            W, H = img_full.size
            x0 = int(ROI["x"] * W); y0 = int(ROI["y"] * H)
            x1 = int((ROI["x"] + ROI["w"]) * W); y1 = int((ROI["y"] + ROI["h"]) * H)
            draw.rectangle([(x0, y0), (x1, y1)], outline=(255, 0, 0), width=4)

        # JPEG pour stream
        b = io.BytesIO()
        img_full.save(b, format="JPEG", quality=85)
        jpg = b.getvalue()

        with frame_cond:
            latest_jpeg = jpg
            latest_frame_small = small
            frame_cond.notify_all()

        time.sleep(0.01)

def motion_worker():
    """Surveille latest_frame_small (dans ROI) et déclenche des photos si mouvement."""
    global last_motion_ts, MOTION_LAST_SCORE
    prev = None
    while True:
        with frame_cond:
            frame_cond.wait(timeout=0.2)
            small = latest_frame_small
        if small is None:
            continue

        Hs, Ws = small.shape
        x0 = max(0, min(Ws - 1, int(ROI["x"] * Ws)))
        y0 = max(0, min(Hs - 1, int(ROI["y"] * Hs)))
        x1 = max(x0 + 1, min(Ws, int((ROI["x"] + ROI["w"]) * Ws)))
        y1 = max(y0 + 1, min(Hs, int((ROI["y"] + ROI["h"]) * Hs)))
        roi_small = small[y0:y1, x0:x1]

        if prev is None or prev.shape != roi_small.shape:
            prev = roi_small; continue

        diff = np.abs(roi_small.astype(np.int16) - prev.astype(np.int16))
        score = float(diff.mean())
        MOTION_LAST_SCORE = score

        if MOTION_ENABLED and (time.time() - last_motion_ts) >= MOTION_COOLDOWN:
            if score >= MOTION_SENS:
                try:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    if MOTION_FULLRES:
                        grabber_pause.set()
                        path = dated_path(f"motion_full_{ts}.jpg")
                        capture_fullres(path)
                        last_motion_ts = time.time()
                    else:
                        path = dated_path(f"motion_{ts}.jpg")
                        capture_quick(path)
                        last_motion_ts = time.time()
                    print(f"[MOTION] Capture: {path} (score={score:.2f}) ROI=({x0},{y0})-({x1},{y1})")
                except Exception as e:
                    print(f"[MOTION] Erreur capture: {e}")
                finally:
                    if MOTION_FULLRES: grabber_pause.clear()

        prev = roi_small
        time.sleep(0.02)

# Démarrage
start_stream(VIDEO_SIZE_DEFAULT)
threading.Thread(target=frame_grabber, daemon=True).start()
threading.Thread(target=motion_worker, daemon=True).start()

# ---------- HTML ----------
INDEX_HTML = """
<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <title>Raspberry Pi HQ – Caméra Web</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 20px; }
    .wrap { display: grid; grid-template-columns: 1fr 480px; gap: 16px; align-items: start; }
    img { max-width: 100%; border-radius: 12px; }
    .card { padding: 12px; border: 1px solid #ddd; border-radius: 12px; }
    .row { display:flex; gap:8px; flex-wrap:wrap; margin: 8px 0; align-items:center; }
    button, select, input { padding: 8px 12px; border-radius: 10px; border: 1px solid #ccc; background:#fff; cursor:pointer; }
    input[type="number"] { width: 110px; }
    input[type="range"] { width: 220px; }
    .muted { color:#666; font-size: 12px; }
    .log { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; background:#fafafa; border:1px solid #eee; padding:8px; border-radius:8px; height:220px; overflow:auto; }
    a { text-decoration: none; }
    .section { margin-top: 10px; }
    .grid2 { display:grid; grid-template-columns: 120px 1fr; gap:6px 10px; align-items:center;}
  </style>
</head>
<body>
  <h1>📷 Raspberry Pi HQ – Interface web</h1>
  <div class="wrap">
    <div class="card">
      <img id="stream" src="/stream.mjpg" alt="Live stream" />
      <div class="muted">Flux MJPEG — recharger la page si l’image se fige.</div>
    </div>

    <div class="card">
      <h3>Contrôles</h3>
      <div class="row">
        <button onclick="snap()">📸 Photo rapide</button>
        <button onclick="snapFull()">📸 Photo pleine résolution (12MP)</button>
      </div>
      <div class="row">
        <button onclick="toggleVideo()" id="videoBtn">⏺️ Enregistrer (H.264)</button>
      </div>

      <div class="row">
        <label>Résolution aperçu:</label>
        <select id="res">
          <option value="640x480">640×480</option>
          <option value="1280x720">1280×720</option>
          <option value="1920x1080" selected>1920×1080</option>
          <option value="1640x1232">1640×1232</option>
        </select>
        <button onclick="setRes()">Appliquer</button>
      </div>

      <div class="row">
        <button onclick="flip('h')">↔️ Flip horizontal</button>
        <button onclick="flip('v')">↕️ Flip vertical</button>
      </div>

      <div class="row">
        <label>Exposition:</label>
        <select id="shutter_pre">
          <option value="auto" selected>Auto</option>
          <option value="33333">1/30 s</option>
          <option value="20000">1/50 s</option>
          <option value="16667">1/60 s</option>
          <option value="10000">1/100 s</option>
          <option value="8000">1/125 s</option>
          <option value="4000">1/250 s</option>
          <option value="2000">1/500 s</option>
          <option value="1000">1/1000 s</option>
          <option value="500">1/2000 s</option>
        </select>
        <button onclick="applyPreShutter()">OK</button>
      </div>

      <div class="row">
        <label>Expo perso:</label>
        <input id="shutter_ms" type="number" min="0.05" step="0.05" placeholder="ms (ex: 8)" />
        <button onclick="applyCustomShutter()">Appliquer (ms)</button>
        <span class="muted">Astuce: 8 ms ≈ 1/125 s</span>
      </div>

      <div class="row">
        <label>ISO:</label>
        <select id="iso">
          <option>100</option><option>200</option><option>400</option>
          <option>800</option><option>1600</option><option>3200</option>
        </select>
        <button onclick="setISO()">OK</button>
      </div>

      <div class="section">
        <h3>Balance des blancs</h3>
        <div class="row">
          <button onclick="wbAuto()">AWB Auto</button>
          <span class="muted">ou</span>
          <label>Préréglage:</label>
          <select id="wb_preset">
            <option value="daylight">Jour</option>
            <option value="cloudy">Nuageux</option>
            <option value="fluorescent">Fluorescent</option>
            <option value="tungsten">Tungstène</option>
            <option value="led_warm">LED chaud</option>
            <option value="led_cool">LED froid</option>
          </select>
          <button onclick="wbPreset()">Appliquer</button>
        </div>
        <div class="row">
          <label>Manuel R/B :</label>
          <input id="wb_rg" type="number" step="0.05" value="1.50" style="width:80px"/>
          <input id="wb_bg" type="number" step="0.05" value="1.80" style="width:80px"/>
          <button onclick="wbManual()">OK</button>
        </div>
        <div class="muted">Astuce : lumière chaude → augmente <b>B</b> (ex. R=1.2, B=2.0). Jour → ~R=1.7, B=1.5.</div>
      </div>

      <div class="section">
        <h3>🔔 Détection de mouvement</h3>
        <div class="row">
          <label>Activer:</label><input id="motion_enable" type="checkbox" onchange="setMotion()"/>
        </div>
        <div class="row">
          <label>Sensibilité:</label>
          <input id="motion_sens" type="range" min="2" max="30" value="8" oninput="sensOut.textContent=this.value"/>
          <span id="sensOut" class="muted">8</span>
        </div>
        <div class="row">
          <label>Cooldown (s):</label>
          <input id="motion_cool" type="number" min="1" step="1" value="5"/>
        </div>
        <div class="row">
          <label>Mode capture:</label>
          <select id="motion_mode">
            <option value="quick" selected>Photo rapide (aperçu)</option>
            <option value="full">Pleine résolution (12MP)</option>
          </select>
        </div>

        <h4>Zone de détection (ROI)</h4>
        <div class="grid2">
          <div>X (%)</div><input id="roi_x" type="range" min="0" max="100" value="0" oninput="roiXOut.textContent=this.value"/>
          <div>Y (%)</div><input id="roi_y" type="range" min="0" max="100" value="0" oninput="roiYOut.textContent=this.value"/>
          <div>Largeur (%)</div><input id="roi_w" type="range" min="5" max="100" value="100" oninput="roiWOut.textContent=this.value"/>
          <div>Hauteur (%)</div><input id="roi_h" type="range" min="5" max="100" value="100" oninput="roiHOut.textContent=this.value"/>
        </div>
        <div class="row muted">
          X=<span id="roiXOut">0</span> Y=<span id="roiYOut">0</span> W=<span id="roiWOut">100</span> H=<span id="roiHOut">100</span>
        </div>
        <div class="row">
          <label>Afficher le cadre ROI:</label>
          <input id="roi_show" type="checkbox" onchange="toggleRoiOverlay()"/>
          <button onclick="applyMotion()">Appliquer</button>
        </div>
        <div class="row">
          <span class="muted">Score courant : <b id="scoreOut">–</b></span>
        </div>
      </div>

      <h3>Conversion MP4</h3>
      <div class="row">
        <label>FPS:</label>
        <select id="fps">
          <option>30</option>
          <option>25</option>
          <option>24</option>
        </select>
        <button onclick="convertLatest()">🎬 Convertir le dernier .h264 en MP4</button>
      </div>

      <h3>Fichiers</h3>
      <div class="row">
        <a href="/files" target="_blank"><button>📁 Ouvrir le dossier</button></a>
      </div>

      <h3>Logs</h3>
      <div id="log" class="log"></div>
    </div>
  </div>

<script>
function log(msg){ const el=document.getElementById('log'); el.textContent += msg+"\\n"; el.scrollTop = el.scrollHeight; }

// --- Photos / Vidéo ---
async function snap(){ const r=await fetch('/snapshot',{method:'POST'}); const j=await r.json(); log("Photo rapide: "+(j.file||j.msg)); }
async function snapFull(){ const r=await fetch('/snapshot_full',{method:'POST'}); const j=await r.json(); log((j.msg||"Photo 12MP")+" -> "+(j.file||"")); document.getElementById('stream').src="/stream.mjpg?ts="+Date.now(); }
let recording=false;
async function toggleVideo(){
  if(!recording){ const r=await fetch('/video/start',{method:'POST'}); const j=await r.json(); log(j.msg||j.error||"start"); recording=true; document.getElementById('videoBtn').textContent="⏹️ Arrêter l'enregistrement"; }
  else{ const r=await fetch('/video/stop',{method:'POST'}); const j=await r.json(); log("Fichier: "+(j.file||j.msg||"stop")); recording=false; document.getElementById('videoBtn').textContent="⏺️ Enregistrer (H.264)"; }
}

// --- Réglages aperçu ---
async function setRes(){ const v=document.getElementById('res').value; const [w,h]=v.split('x').map(Number); const r=await fetch(`/resolution?w=${w}&h=${h}`,{method:'POST'}); const j=await r.json(); log(j.msg); document.getElementById('stream').src="/stream.mjpg?ts="+Date.now(); }
async function flip(axis){ const r=await fetch(`/flip?axis=${axis}`,{method:'POST'}); const j=await r.json(); log(j.msg); document.getElementById('stream').src="/stream.mjpg?ts="+Date.now(); }

// --- Expo / ISO ---
async function ae(enable){ const r=await fetch(`/ae?enable=${enable}`,{method:'POST'}); const j=await r.json(); log(j.msg); }
async function setISO(){ const iso=parseInt(document.getElementById('iso').value,10); const r=await fetch(`/iso?value=${iso}`,{method:'POST'}); const j=await r.json(); log(j.msg); }
async function applyPreShutter(){ const v=document.getElementById('shutter_pre').value;
  if(v==='auto'){ const r=await fetch('/exposure?mode=auto',{method:'POST'}); const j=await r.json(); log(j.msg); }
  else{ const us=parseInt(v,10); const r=await fetch(`/exposure?us=${us}`,{method:'POST'}); const j=await r.json(); log(j.msg); } }
async function applyCustomShutter(){ const ms=parseFloat(document.getElementById('shutter_ms').value); if(isNaN(ms)||ms<=0){ log("Valeur ms invalide."); return; } const us=Math.round(ms*1000); const r=await fetch(`/exposure?us=${us}`,{method:'POST'}); const j=await r.json(); log(j.msg); }

// --- WB ---
async function wbAuto(){ const r=await fetch('/wb?auto=true',{method:'POST'}); const j=await r.json(); log(j.msg||'WB auto'); }
async function wbPreset(){ const p=document.getElementById('wb_preset').value; const r=await fetch(`/wb?preset=${p}`,{method:'POST'}); const j=await r.json(); log(j.msg||('preset '+p)); }
async function wbManual(){ const rg=parseFloat(document.getElementById('wb_rg').value); const bg=parseFloat(document.getElementById('wb_bg').value);
  if(isNaN(rg)||isNaN(bg)){ log('Valeurs WB invalides'); return; }
  const r=await fetch(`/wb?rg=${rg}&bg=${bg}`,{method:'POST'}); const j=await r.json(); log(j.msg||'WB manuel'); }

// --- Motion ---
function setMotion(){ const en=document.getElementById('motion_enable').checked; fetch(`/motion?enable=${en}`,{method:'POST'}).then(r=>r.json()).then(j=>log(j.msg)); }
async function applyMotion(){
  const sens=parseFloat(document.getElementById('motion_sens').value);
  const cool=parseFloat(document.getElementById('motion_cool').value);
  const mode=document.getElementById('motion_mode').value;
  let x=parseInt(document.getElementById('roi_x').value,10)/100;
  let y=parseInt(document.getElementById('roi_y').value,10)/100;
  let w=parseInt(document.getElementById('roi_w').value,10)/100;
  let h=parseInt(document.getElementById('roi_h').value,10)/100;
  w=Math.max(0.05,Math.min(1.0,w)); h=Math.max(0.05,Math.min(1.0,h));
  x=Math.max(0.0,Math.min(1.0-w,x)); y=Math.max(0.0,Math.min(1.0-h,y));
  const r1=await fetch(`/motion_settings?sens=${sens}&cool=${cool}&mode=${mode}`,{method:'POST'}); const j1=await r1.json(); log(j1.msg);
  const r2=await fetch(`/motion_roi?x=${x}&y=${y}&w=${w}&h=${h}`,{method:'POST'}); const j2=await r2.json(); log(j2.msg);
}
function toggleRoiOverlay(){ const show=document.getElementById('roi_show').checked; fetch(`/motion_roi_overlay?show=${show}`,{method:'POST'}).then(r=>r.json()).then(j=>log(j.msg)); }

// --- Conversion ---
async function convertLatest(){ const fps=document.getElementById('fps').value; const r=await fetch(`/convert_latest?fps=${fps}`,{method:'POST'}); const j=await r.json(); if(j.ok){ log(`Converti: ${j.src} -> ${j.dst}`); } else { log(`Erreur conversion: ${j.msg||j.error}`); } }

// --- Polling score (2x/s) ---
async function pollScore(){ try{ const r=await fetch('/motion_score'); const j=await r.json(); document.getElementById('scoreOut').textContent=(j.score!==undefined?j.score:'–'); }catch(_){ } }
setInterval(pollScore, 500);
</script>

</body>
</html>
"""

# ---------- Routes ----------
@app.route("/")
def index():
    return render_template_string(INDEX_HTML)

@app.route("/stream.mjpg")
def stream():
    """Diffuse le dernier JPEG capturé, en multipart MJPEG."""
    def gen():
        last_sent = None
        while True:
            with frame_cond:
                frame_cond.wait(timeout=0.5)
                jpg = latest_jpeg
            if jpg and jpg is not last_sent:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n"
                       b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" +
                       jpg + b"\r\n")
                last_sent = jpg
            else:
                time.sleep(0.01)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

# ---- Captures ----
@app.route("/snapshot", methods=["POST"])
def snapshot():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = dated_path(f"photo_{ts}.jpg")
    capture_quick(path)
    rel = os.path.relpath(path, FILES_DIR)
    return jsonify({"ok": True, "file": f"/files/{rel}"})

@app.route("/snapshot_full", methods=["POST"])
def snapshot_full():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = dated_path(f"photo_full_{ts}.jpg")
    try:
        grabber_pause.set()
        capture_fullres(path)
        rel = os.path.relpath(path, FILES_DIR)
        return jsonify({"ok": True, "file": f"/files/{rel}",
                        "msg": f"Photo 12MP prise: {STILL_SIZE[0]}x{STILL_SIZE[1]}"})
    except Exception as e:
        return jsonify({"ok": False, "msg": f"Erreur: {e}"}), 500
    finally:
        grabber_pause.clear()

# ---- Enregistrement vidéo (H.264) ----
@app.route("/video/start", methods=["POST"])
def video_start():
    with video_lock:
        if video_recording["active"]:
            return jsonify({"ok": False, "msg": "Déjà en cours."}), 400
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = dated_path(f"video_{ts}.h264")
        try:
            picam2.start_encoder(H264Encoder(), FileOutput(path))
            video_recording["active"] = True
            video_recording["path"] = path
            return jsonify({"ok": True, "msg": "Enregistrement lancé (H.264 brut)."})
        except Exception as e:
            return jsonify({"ok": False, "msg": f"Erreur: {e}"}), 500

@app.route("/video/stop", methods=["POST"])
def video_stop():
    with video_lock:
        if not video_recording["active"]:
            return jsonify({"ok": False, "msg": "Pas d'enregistrement actif."}), 400
        try:
            picam2.stop_encoder()
            video_recording["active"] = False
            p = video_recording["path"]
            rel = os.path.relpath(p, FILES_DIR)
            return jsonify({"ok": True, "file": f"/files/{rel}"})
        except Exception as e:
            return jsonify({"ok": False, "msg": f"Erreur: {e}"}), 500

# ---- Réglages (flip / résolution / expo / ISO) ----
@app.route("/resolution", methods=["POST"])
def resolution():
    w = int(request.args.get("w", 1280))
    h = int(request.args.get("h", 720))
    try:
        grabber_pause.set()
        start_stream((w, h))
        return jsonify({"ok": True, "msg": f"Résolution aperçu appliquée: {w}×{h}"})
    except Exception as e:
        return jsonify({"ok": False, "msg": f"Erreur: {e}"}), 500
    finally:
        grabber_pause.clear()

@app.route("/flip", methods=["POST"])
def flip():
    global HFLIP, VFLIP
    axis = request.args.get("axis", "h")
    if axis == "h":
        HFLIP = not HFLIP; axis_name = "horizontal"
    else:
        VFLIP = not VFLIP; axis_name = "vertical"
    try:
        grabber_pause.set()
        start_stream()
        state = (HFLIP if axis == "h" else VFLIP)
        return jsonify({"ok": True, "msg": f"Flip {axis_name} = {'ON' if state else 'OFF'}"})
    except Exception as e:
        return jsonify({"ok": False, "msg": f"Erreur: {e}"}), 500
    finally:
        grabber_pause.clear()

@app.route("/ae", methods=["POST"])
def ae():
    enable = request.args.get("enable", "true").lower() == "true"
    try:
        picam2.set_controls({"AeEnable": enable})
        return jsonify({"ok": True, "msg": f"Exposition auto = {enable}"})
    except Exception as e:
        return jsonify({"ok": False, "msg": f"Erreur: {e}"}), 500

@app.route("/iso", methods=["POST"])
def iso():
    val = int(request.args.get("value", 100))
    try:
        picam2.set_controls({"AeEnable": False})
        gain = max(1.0, min(32.0, val / 100.0))   # ISO ≈ 100 × AnalogueGain
        picam2.set_controls({"AnalogueGain": float(gain)})
        return jsonify({"ok": True, "msg": f"ISO approx. {val} (gain={gain:.2f})"})
    except Exception as e:
        return jsonify({"ok": False, "msg": f"Erreur: {e}"}), 500

@app.route("/exposure", methods=["POST"])
def exposure():
    mode = request.args.get("mode", "").lower()
    if mode == "auto":
        try:
            picam2.set_controls({"AeEnable": True})
            return jsonify({"ok": True, "msg": "Exposition automatique activée"})
        except Exception as e:
            return jsonify({"ok": False, "msg": f"Erreur: {e}"}), 500
    us = request.args.get("us")
    if not us:
        return jsonify({"ok": False, "msg": "Paramètre requis: mode=auto ou us=<microsecondes>"}), 400
    try:
        us = int(float(us))
        us = max(50, min(100_000, us))  # 0.05 ms .. 100 ms
        picam2.set_controls({"AeEnable": False, "ExposureTime": us})
        ms = us / 1000.0
        return jsonify({"ok": True, "msg": f"Exposition manuelle = {us} µs (~{ms:.2f} ms)"})
    except Exception as e:
        return jsonify({"ok": False, "msg": f"Erreur: {e}"}), 500

# ---- WB endpoints ----
@app.route("/wb", methods=["POST"])
def wb():
    """Balance des blancs:
       - /wb?auto=true -> AWB auto
       - /wb?preset=daylight|cloudy|fluorescent|tungsten|led_warm|led_cool
       - /wb?rg=1.5&bg=1.8 -> manuel: désactive AWB et fixe ColourGains
    """
    try:
        # Auto
        if request.args.get("auto", "").lower() in ("1", "true", "on"):
            picam2.set_controls({"AwbEnable": True})
            return jsonify({"ok": True, "msg": "WB auto activée"})

        # Preset
        preset = request.args.get("preset", "").lower()
        if preset:
            if preset not in WB_PRESETS:
                return jsonify({"ok": False, "msg": f"Preset inconnu: {preset}"}), 400
            rg, bg = WB_PRESETS[preset]
            picam2.set_controls({"AwbEnable": False, "ColourGains": (float(rg), float(bg))})
            return jsonify({"ok": True, "msg": f"WB préréglé '{preset}': rg={rg:.2f}, bg={bg:.2f}"})

        # Manuel
        rg = request.args.get("rg", "")
        bg = request.args.get("bg", "")
        if rg and bg:
            rg = float(rg); bg = float(bg)
            picam2.set_controls({"AwbEnable": False, "ColourGains": (rg, bg)})
            return jsonify({"ok": True, "msg": f"WB manuel: rg={rg:.2f}, bg={bg:.2f}"})

        return jsonify({"ok": False, "msg": "Spécifie auto=true, preset=..., ou rg & bg"}), 400
    except Exception as e:
        return jsonify({"ok": False, "msg": f"Erreur WB: {e}"}), 500

# ---- Motion endpoints ----
@app.route("/motion", methods=["POST"])
def motion_toggle():
    global MOTION_ENABLED
    en = request.args.get("enable", "false").lower() == "true"
    MOTION_ENABLED = en
    return jsonify({"ok": True, "msg": f"Détection de mouvement = {'ON' if en else 'OFF'}"})

@app.route("/motion_settings", methods=["POST"])
def motion_settings():
    global MOTION_SENS, MOTION_COOLDOWN, MOTION_FULLRES
    try:
        MOTION_SENS = float(request.args.get("sens", MOTION_SENS))
        MOTION_COOLDOWN = float(request.args.get("cool", MOTION_COOLDOWN))
        mode = request.args.get("mode", "quick")
        MOTION_FULLRES = (mode == "full")
        return jsonify({"ok": True, "msg": f"Motion réglé: sens={MOTION_SENS:.1f}, cooldown={MOTION_COOLDOWN:.0f}s, mode={'12MP' if MOTION_FULLRES else 'rapide'}"})
    except Exception as e:
        return jsonify({"ok": False, "msg": f"Erreur: {e}"}), 400

@app.route("/motion_roi", methods=["POST"])
def motion_roi():
    """Définit ROI en fractions 0..1 pour x,y,w,h (clampé)."""
    try:
        x = float(request.args.get("x", ROI["x"]))
        y = float(request.args.get("y", ROI["y"]))
        w = float(request.args.get("w", ROI["w"]))
        h = float(request.args.get("h", ROI["h"]))
        w = max(0.05, min(1.0, w))
        h = max(0.05, min(1.0, h))
        x = max(0.0, min(1.0 - w, x))
        y = max(0.0, min(1.0 - h, y))
        ROI.update({"x": x, "y": y, "w": w, "h": h})
        return jsonify({"ok": True, "msg": f"ROI = x:{x:.2f} y:{y:.2f} w:{w:.2f} h:{h:.2f}"})
    except Exception as e:
        return jsonify({"ok": False, "msg": f"Erreur ROI: {e}"}), 400

@app.route("/motion_roi_overlay", methods=["POST"])
def motion_roi_overlay():
    global SHOW_ROI
    SHOW_ROI = request.args.get("show", "false").lower() == "true"
    return jsonify({"ok": True, "msg": f"Overlay ROI = {'ON' if SHOW_ROI else 'OFF'}"})

@app.route("/motion_score", methods=["GET"])
def motion_score():
    return jsonify({"ok": True, "score": round(MOTION_LAST_SCORE, 2), "cooldown": MOTION_COOLDOWN, "enabled": MOTION_ENABLED})

# ---- Conversion H.264 -> MP4 ----
def latest_h264():
    # cherche récursivement dans sous-dossiers datés
    files = sorted(glob.glob(os.path.join(FILES_DIR, "**", "*.h264"), recursive=True))
    return files[-1] if files else None

def ffmpeg_exists():
    return subprocess.call(["which", "ffmpeg"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0

@app.route("/convert_latest", methods=["POST"])
def convert_latest():
    if not ffmpeg_exists():
        return jsonify({"ok": False, "msg": "ffmpeg non installé (sudo apt install -y ffmpeg)."}), 500
    src = latest_h264()
    if not src:
        return jsonify({"ok": False, "msg": "Aucun fichier .h264 trouvé."}), 404
    fps = int(request.args.get("fps", 30))
    dst = os.path.splitext(src)[0] + ".mp4"
    cmd = ["ffmpeg", "-y", "-r", str(fps), "-i", src, "-c", "copy", dst]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode == 0 and os.path.exists(dst):
        return jsonify({"ok": True,
                        "src": f"/files/{os.path.relpath(src, FILES_DIR)}",
                        "dst": f"/files/{os.path.relpath(dst, FILES_DIR)}"})
    return jsonify({"ok": False, "msg": "Conversion échouée.", "stderr": p.stderr[-400:]}), 500

@app.route("/convert", methods=["POST"])
def convert_one():
    if not ffmpeg_exists():
        return jsonify({"ok": False, "msg": "ffmpeg non installé (sudo apt install -y ffmpeg)."}), 500
    filename = request.args.get("file", "")
    if not filename.endswith(".h264"):
        return jsonify({"ok": False, "msg": "Paramètre file invalide (attendu: .h264)."}), 400
    src = os.path.join(FILES_DIR, filename)
    if not os.path.exists(src):
        return jsonify({"ok": False, "msg": "Fichier introuvable."}), 404
    fps = int(request.args.get("fps", 30))
    dst = os.path.splitext(src)[0] + ".mp4"
    cmd = ["ffmpeg", "-y", "-r", str(fps), "-i", src, "-c", "copy", dst]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode == 0 and os.path.exists(dst):
        return jsonify({"ok": True,
                        "src": f"/files/{os.path.relpath(src, FILES_DIR)}",
                        "dst": f"/files/{os.path.relpath(dst, FILES_DIR)}"})
    return jsonify({"ok": False, "msg": "Conversion échouée.", "stderr": p.stderr[-400:]}), 500

# ---- Fichiers / navigation ----
@app.route("/files")
def files_index():
    # parcourt récursivement pour afficher /YYYY-MM-DD/...
    items = []
    for root, _, files in os.walk(FILES_DIR):
        relroot = os.path.relpath(root, FILES_DIR)
        if relroot == ".": relroot = ""
        for fn in sorted(files):
            items.append(os.path.join(relroot, fn))
    links = "\n".join(f'<li><a href="/files/{path}" target="_blank">{path}</a></li>'
                      for path in sorted(items))
    return f"<h2>Captures</h2><ul>{links}</ul>"

@app.route("/files/<path:fn>")
def files_serve(fn):
    # fn est un chemin relatif (ex: 2025-09-21/photo_x.jpg)
    return send_from_directory(FILES_DIR, fn, as_attachment=False)

# ---------- Run ----------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, threaded=True)