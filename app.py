import os
import cv2
import json
import uuid
import sqlite3
import requests
import numpy as np
from ultralytics import YOLO
from flask import Flask, request, jsonify, render_template_string, send_from_directory, session, redirect, url_for
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')
app.secret_key = 'kunci_rahsia_bio_scanner_futuristik_2026'
PORT = 3000
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ----------------- KONFIGURASI THINGSPEAK (ESP32) -----------------
THINGSPEAK_CHANNEL_ID = "3598223"
THINGSPEAK_READ_API_KEY = "93I1RZBZGMO7FMYV"  # Masukkan Read API Key jika channel Private; biarkan "" jika Public

def get_thingspeak_sensor():
    url = f"https://api.thingspeak.com/channels/{THINGSPEAK_CHANNEL_ID}/feeds/last.json"
    params = {"api_key": THINGSPEAK_READ_API_KEY} if THINGSPEAK_READ_API_KEY else {}
    try:
        res = requests.get(url, params=params, timeout=5)
        if res.status_code == 200:
            data = res.json()
            return {
                "air_temp": round(float(data.get("field1") or 0), 2),
                "air_hum": round(float(data.get("field2") or 0), 2),
                "water_temp": round(float(data.get("field3") or 0), 2),
                "ec": round(float(data.get("field4") or 0), 2),
                "tds": round(float(data.get("field5") or 0), 2)
            }
    except Exception as e:
        print(f"⚠️ Ralat menarik data ThingSpeak: {e}")
    return {"air_temp": 0.0, "air_hum": 0.0, "water_temp": 0.0, "ec": 0.0, "tds": 0.0}

# ----------------- MUAT NAIK MODEL YOLOV8 -----------------
yolo_model = YOLO('yolov8n.pt')

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ----------------- SETUP DATABASE SQLITE -----------------
def init_db():
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'pokok.db'))
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS pengguna (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS rekod_pokok (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            nama_pokok TEXT DEFAULT 'Tanaman #1',
            hari_ke INTEGER DEFAULT 1,
            jenis_pokok TEXT,
            tinggi_cm REAL,
            peringkat TEXT,
            nama_fail TEXT,
            air_temp REAL DEFAULT 0,
            air_hum REAL DEFAULT 0,
            water_temp REAL DEFAULT 0,
            ec REAL DEFAULT 0,
            tds REAL DEFAULT 0,
            tarikh TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES pengguna(id)
        )
    """)
    # Pastikan lajur sensor wujud jika guna database lama
    existing_cols = [col[1] for col in cursor.execute("PRAGMA table_info(rekod_pokok)").fetchall()]
    for col_name in ['air_temp', 'air_hum', 'water_temp', 'ec', 'tds']:
        if col_name not in existing_cols:
            cursor.execute(f"ALTER TABLE rekod_pokok ADD COLUMN {col_name} REAL DEFAULT 0")
    conn.commit()
    conn.close()

init_db()

def tentukan_peringkat(tinggi_cm):
    if tinggi_cm <= 5.0:
        return "Tunas / Anak Pokok Kecil (Seedling)"
    elif 5.0 < tinggi_cm <= 25.0:
        return "Sedang Membesar (Vegetative)"
    else:
        return "Pokok Matang / Besar (Mature)"

# ----------------- ENJIN ANALISIS DINAMIK (YOLOV8 + OPENCV) -----------------
def analisis_imej_dinamik(img_path, h_crop, h_full, skala_jarak=28.0):
    img = cv2.imread(img_path)
    h_orig, w_orig, _ = img.shape

    results = yolo_model(img_path)
    boxes = results[0].boxes

    max_box_height = 0
    best_box = None

    if len(boxes) > 0:
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            box_h = y2 - y1
            if box_h > max_box_height and box_h < (h_orig * 0.98):
                max_box_height = box_h
                best_box = (int(x1), int(y1), int(x2), int(y2))

    if best_box is not None:
        x1, y1, x2, y2 = best_box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 136), 2)
        cv2.putText(img, "YOLOv8 Detected", (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 136), 2)
        tinggi_px = max_box_height
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 229, 255), 2)
            cv2.putText(img, "Auto-Contour Detected", (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 229, 255), 2)
            tinggi_px = h
        else:
            tinggi_px = h_orig

    nisbah_petak = float(h_crop) / float(h_full) if h_full > 0 else 1.0
    nisbah_objek = float(tinggi_px) / float(h_orig) if h_orig > 0 else 1.0
    
    tinggi_cm = round(nisbah_petak * nisbah_objek * skala_jarak, 2)
    tinggi_cm = max(1.5, tinggi_cm)

    cv2.putText(img, f"Tinggi: {tinggi_cm} cm", (10, min(35, h_orig - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 136), 2)
    
    cv2.imwrite(img_path, img)
    return tinggi_cm

# ----------------- FRONTEND UI (HTML + JAVASCRIPT) -----------------
HTML_PAGE = """
<!DOCTYPE html>
<html lang="ms">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>BIO-SCANNER // Hydroponic Multi-Box Manual Crop</title>
    <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Rajdhani:wght@500;600;700&display=swap" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            background: radial-gradient(circle at center, #0c2017 0%, #050e0a 70%, #020805 100%);
            color: #e0f2fe; font-family: 'Rajdhani', sans-serif; min-height: 100vh; padding: 20px 10px;
        }
        .main-wrapper { max-width: 780px; margin: auto; }
        .header-title { text-align: center; font-family: 'Orbitron', sans-serif; font-size: 24px; color: #00ff88; margin-bottom: 4px; letter-spacing: 2px; }
        .subtitle { text-align: center; font-size: 13px; color: #8da399; margin-bottom: 20px; letter-spacing: 1px; }
        
        .user-bar { display: flex; justify-content: space-between; align-items: center; background: rgba(0, 255, 136, 0.05); border: 1px solid rgba(0, 255, 136, 0.2); padding: 10px 16px; border-radius: 10px; margin-bottom: 15px; }
        .btn-logout { background: rgba(255, 42, 109, 0.2); color: #ff2a6d; border: 1px solid #ff2a6d; padding: 4px 10px; border-radius: 6px; cursor: pointer; font-family: 'Orbitron', sans-serif; font-size: 11px; }
        
        .auth-card { background: rgba(15, 32, 24, 0.85); border: 1px solid rgba(0, 255, 136, 0.3); border-radius: 16px; padding: 30px; margin-top: 30px; }
        .auth-toggle { display: flex; gap: 10px; margin-bottom: 20px; }
        .auth-toggle button { flex: 1; padding: 10px; background: rgba(5, 14, 10, 0.8); border: 1px solid rgba(0, 255, 136, 0.3); color: #8da399; font-family: 'Orbitron', sans-serif; border-radius: 8px; cursor: pointer; }
        .auth-toggle button.active { background: rgba(0, 255, 136, 0.2); color: #00ff88; border-color: #00ff88; }
        
        .tab-nav { display: flex; gap: 8px; margin-bottom: 20px; justify-content: center; }
        .tab-btn { flex: 1; padding: 12px 8px; background: rgba(15, 32, 24, 0.8); border: 1px solid rgba(0, 255, 136, 0.2); color: #8da399; font-family: 'Orbitron', sans-serif; font-size: 12px; border-radius: 8px; cursor: pointer; text-align: center; }
        .tab-btn.active { background: rgba(0, 255, 136, 0.15); border-color: #00ff88; color: #00ff88; font-weight: bold; box-shadow: 0 0 12px rgba(0,255,136,0.2); }
        .tab-content { display: none; background: rgba(15, 32, 24, 0.75); border: 1px solid rgba(0, 255, 136, 0.3); border-radius: 16px; padding: 24px; }
        .tab-content.active { display: block; animation: fadeIn 0.4s ease; }

        .mode-switch { display: flex; gap: 10px; margin-bottom: 16px; }
        .mode-btn { flex: 1; padding: 10px; background: rgba(5, 14, 10, 0.9); border: 1px solid rgba(0, 229, 255, 0.3); color: #8da399; border-radius: 8px; font-family: 'Orbitron', sans-serif; font-size: 11px; cursor: pointer; text-align: center; }
        .mode-btn.active { background: rgba(0, 229, 255, 0.2); border-color: #00e5ff; color: #00e5ff; font-weight: bold; }
        
        .form-group { margin-bottom: 14px; text-align: left; }
        label { display: block; font-size: 13px; color: #00e5ff; margin-bottom: 5px; letter-spacing: 1px; }
        input[type="text"], input[type="number"], input[type="password"] { width: 100%; padding: 10px 14px; background: rgba(5, 14, 10, 0.9); border: 1px solid rgba(0, 255, 136, 0.3); border-radius: 8px; color: #00ff88; font-family: 'Orbitron', sans-serif; font-size: 14px; outline: none; }
        input:focus { border-color: #00ff88; box-shadow: 0 0 10px rgba(0, 255, 136, 0.4); }
        
        .upload-box { border: 2px dashed rgba(0, 255, 136, 0.4); border-radius: 12px; padding: 15px; text-align: center; background: rgba(0, 255, 136, 0.02); cursor: pointer; margin-bottom: 12px; }
        .canvas-container { position: relative; display: inline-block; max-width: 100%; margin-top: 10px; }
        canvas { max-width: 100%; height: auto; border-radius: 8px; border: 1px solid #00ff88; cursor: crosshair; touch-action: none; }

        .crop-controls { display: none; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 16px; background: rgba(5, 14, 10, 0.8); padding: 10px 14px; border-radius: 8px; border: 1px solid rgba(0, 229, 255, 0.3); flex-wrap: wrap; }
        .btn-mini { padding: 6px 12px; border-radius: 6px; font-family: 'Orbitron', sans-serif; font-size: 11px; cursor: pointer; border: 1px solid; }
        .btn-undo { background: rgba(255, 209, 102, 0.15); color: #ffd166; border-color: #ffd166; }
        .btn-reset { background: rgba(255, 42, 109, 0.15); color: #ff2a6d; border-color: #ff2a6d; }
        
        .btn-scan { width: 100%; padding: 14px; background: linear-gradient(135deg, #00e5ff 0%, #00ff88 100%); color: #050e0a; font-family: 'Orbitron', sans-serif; font-weight: 700; font-size: 14px; border: none; border-radius: 8px; cursor: pointer; }
        .btn-scan:hover { box-shadow: 0 0 20px rgba(0, 255, 136, 0.6); }

        .result-hud { margin-top: 20px; display: none; background: rgba(5, 14, 10, 0.85); border: 1px solid rgba(0, 229, 255, 0.3); border-radius: 10px; padding: 16px; }
        .hud-row { display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid rgba(255, 255, 255, 0.05); }
        .hud-label { font-size: 13px; color: #8da399; }
        .hud-val { font-family: 'Orbitron', sans-serif; font-size: 14px; color: #00e5ff; }

        .sensor-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr)); gap: 8px; margin: 12px 0; background: rgba(0, 255, 136, 0.06); border: 1px solid rgba(0, 255, 136, 0.25); padding: 10px; border-radius: 8px; text-align: center; }
        .sensor-chip span { display: block; font-size: 11px; color: #8da399; }
        .sensor-chip b { font-family: 'Orbitron', sans-serif; font-size: 13px; color: #00ff88; }

        .batch-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 10px; margin-top: 12px; }
        .batch-item { background: rgba(15, 32, 24, 0.9); border: 1px solid rgba(0, 255, 136, 0.3); border-radius: 8px; padding: 10px; text-align: left; }
        .batch-item img { width: 100%; height: 110px; object-fit: cover; border-radius: 6px; border: 1px solid #00e5ff; margin-bottom: 6px; }

        .charts-grid { display: grid; grid-template-columns: 1fr; gap: 20px; margin-top: 15px; }
        .charts-grid-two { display: grid; grid-template-columns: 1fr 1fr; gap: 15px; }
        @media (max-width: 600px) { .charts-grid-two { grid-template-columns: 1fr; } }

        .chart-box { background: rgba(5, 14, 10, 0.6); border-radius: 12px; padding: 15px; border: 1px solid rgba(0, 255, 136, 0.2); text-align: center; }
        .chart-title { font-family: 'Orbitron', sans-serif; font-size: 12px; color: #00e5ff; margin-bottom: 10px; text-transform: uppercase; }

        .card { background: rgba(5, 14, 10, 0.7); border: 1px solid rgba(0, 255, 136, 0.2); border-radius: 10px; padding: 12px; margin-bottom: 12px; display: flex; align-items: center; justify-content: space-between; gap: 10px; }
        .card img { width: 75px; height: 75px; object-fit: cover; border-radius: 6px; border: 1px solid #00e5ff; flex-shrink: 0; }
        .folder-badge { display: inline-block; background: rgba(0, 229, 255, 0.1); border: 1px solid rgba(0, 229, 255, 0.3); color: #00e5ff; font-size: 11px; padding: 2px 6px; border-radius: 4px; margin-top: 4px; font-family: monospace; word-break: break-all; }
        .sensor-mini { font-size: 11px; color: #a7f3d0; margin-top: 4px; background: rgba(0,255,136,0.08); padding: 3px 6px; border-radius: 4px; display: inline-block; }
        .btn-delete { background: transparent; color: #ff2a6d; border: 1px solid #ff2a6d; padding: 6px 10px; border-radius: 6px; font-size: 12px; cursor: pointer; flex-shrink: 0; }
        select { width: 100%; padding: 10px; background: rgba(5, 14, 10, 0.9); border: 1px solid #00ff88; color: #00ff88; border-radius: 8px; font-family: 'Orbitron', sans-serif; }
        
        @keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
    </style>
</head>
<body>
    <div class="main-wrapper">
        <h2 class="header-title">🌿 BIO-SCANNER 4.0</h2>
        <p class="subtitle">HYDROPONIC MULTI-BOX MANUAL CROP + ESP32 IOT SENSOR</p>

        {% if not session.get('user_id') %}
        <div class="auth-card">
            <div class="auth-toggle">
                <button id="btnTabLogin" class="active" onclick="toggleAuth('login')">LOG MASUK</button>
                <button id="btnTabRegister" onclick="toggleAuth('register')">DAFTAR AKAUN</button>
            </div>
            <form id="formLogin" onsubmit="handleLogin(event)">
                <div class="form-group"><label>USERNAME:</label><input type="text" id="loginUsername" required placeholder="Masukkan ID"></div>
                <div class="form-group"><label>KATA LALUAN:</label><input type="password" id="loginPassword" required placeholder="••••••••"></div>
                <button type="submit" class="btn-scan">LOG MASUK</button>
            </form>
            <form id="formRegister" onsubmit="handleRegister(event)" style="display:none;">
                <div class="form-group"><label>USERNAME BAHARU:</label><input type="text" id="regUsername" required placeholder="Contoh: PetaniBotani"></div>
                <div class="form-group"><label>KATA LALUAN BAHARU:</label><input type="password" id="regPassword" required placeholder="••••••••"></div>
                <button type="submit" class="btn-scan">DAFTAR AKAUN</button>
            </form>
        </div>
        {% else %}
        <div class="user-bar">
            <div>⚡ LOGGED IN AS: <b style="color:#00ff88;">{{ session.get('username') }}</b></div>
            <a href="/logout"><button class="btn-logout">LOG KELUAR</button></a>
        </div>

        <div class="tab-nav">
            <div class="tab-btn active" onclick="switchTab('scanTab', this)">📷 IMBASAN TANAMAN</div>
            <div class="tab-btn" onclick="switchTab('growthTab', this); loadGrowthData();">📈 ANALISIS CARTA</div>
            <div class="tab-btn" onclick="switchTab('historyTab', this)">📜 LOG REKOD</div>
        </div>

        <div id="scanTab" class="tab-content active">
            <label>PILIH MOD MANUAL CROP:</label>
            <div class="mode-switch">
                <div id="btnModeBatch" class="mode-btn active" onclick="setScanMode('batch')">🌱 MULTI-CROP (1-6 POKOK SERENTAK)</div>
                <div id="btnModeSingle" class="mode-btn" onclick="setScanMode('single')">🎯 SINGLE CROP (1 POKOK)</div>
            </div>

            <div class="form-group">
                <label id="labelNamaInput">NAMA RAK / KUMPULAN HIDROPONIK (AUTO-NOMBOR #1 - #6):</label>
                <input type="text" id="namaPokok" value="Rak_A" placeholder="Contoh: Rak_A atau Sawi">
            </div>
            <div class="form-group">
                <label>HARI KE- (DAY):</label>
                <input type="number" id="hariKe" value="1" min="1">
            </div>

            <div class="upload-box" onclick="triggerUpload(event)">
                <div style="font-size:28px; color:#00ff88;">📷</div>
                <p id="uploadText" style="color:#00ff88; font-weight:600; margin-top:2px;">Klik untuk Ambil / Upload Gambar Rak Hidroponik</p>
                <div class="canvas-container">
                    <canvas id="cropCanvas" style="display:none;"></canvas>
                </div>
                <p id="dragHint" style="display:none; color:#00e5ff; font-size:12px; margin-top:6px;">✨ Tarik (Drag) petak di atas setiap pokok satu persatu (#1 hingga #6).</p>
            </div>
            <input type="file" id="cameraInput" style="display:none" accept="image/*" capture="environment" onchange="loadCanvasImage()">

            <div id="cropControls" class="crop-controls">
                <div style="font-size:12px; color:#00ff88; font-family:'Orbitron';">
                    PETAK DILAKAR: <b id="boxCountLabel">0 / 6</b>
                </div>
                <div style="display:flex; gap:6px;">
                    <button type="button" class="btn-mini btn-undo" onclick="undoLastBox()">↩ UNDO PETAK</button>
                    <button type="button" class="btn-mini btn-reset" onclick="resetAllBoxes()">🗑 RESET SEMUA</button>
                </div>
            </div>

            <button class="btn-scan" id="btnSubmitScan" onclick="uploadImage()">POTONG & ANALISIS POKOK TERPILIH</button>

            <div id="resultHud" class="result-hud"></div>
        </div>

        <div id="growthTab" class="tab-content">
            <div class="form-group">
                <label>PILIH LABEL POKOK UNTUK CARTA GARIS MASA:</label>
                <select id="selectPokok" onchange="renderLineChart()"></select>
            </div>

            <div class="charts-grid">
                <div class="chart-box">
                    <div class="chart-title">📈 Trend Ketinggian Pokok (Garis Masa)</div>
                    <canvas id="lineChart"></canvas>
                </div>

                <div class="charts-grid-two">
                    <div class="chart-box">
                        <div class="chart-title">📊 Perbandingan Tinggi Terkini Semua Pokok</div>
                        <canvas id="barChart"></canvas>
                    </div>

                    <div class="chart-box">
                        <div class="chart-title">🍩 Taburan Peringkat Tanaman</div>
                        <canvas id="donutChart"></canvas>
                    </div>
                </div>
            </div>

            <div id="growthSummary" style="margin-top:15px; background:rgba(5,14,10,0.8); padding:12px; border-radius:8px; border:1px solid rgba(0,255,136,0.2);">
                <p style="font-size:13px; color:#8da399;">Sila imbas dan simpan rekod pokok untuk melihat draf visualisasi pertumbuhan.</p>
            </div>
        </div>

        <div id="historyTab" class="tab-content">
            <div id="historyContainer"><p style="color:#8da399;">Memuatkan log rekod...</p></div>
        </div>
        {% endif %}
    </div>

    <script>
        let rawImage = new Image();
        let canvas = document.getElementById('cropCanvas');
        let ctx = canvas ? canvas.getContext('2d') : null;
        let isDragging = false;
        let startX, startY, endX, endY;
        let cropBoxes = [];
        let scanMode = 'batch';
        const BOX_COLORS = ['#00ff88', '#00e5ff', '#ffd166', '#ff6b6b', '#c77dff', '#4cc9f0'];

        function updateBoxCounter() {
            const label = document.getElementById('boxCountLabel');
            if (!label) return;
            label.innerText = scanMode === 'batch' ? `${cropBoxes.length} / 6 Pokok` : `${cropBoxes.length} / 1 Pokok`;
        }

        function setScanMode(mode) {
            scanMode = mode;
            document.getElementById('btnModeBatch').classList.toggle('active', mode === 'batch');
            document.getElementById('btnModeSingle').classList.toggle('active', mode === 'single');

            if (mode === 'batch') {
                document.getElementById('labelNamaInput').innerText = "NAMA RAK / KUMPULAN HIDROPONIK (AUTO-NOMBOR #1 - #6):";
                document.getElementById('namaPokok').value = "Rak_A";
                document.getElementById('btnSubmitScan').innerText = "POTONG & ANALISIS POKOK TERPILIH";
                document.getElementById('dragHint').innerText = "✨ Tarik (Drag) petak di atas setiap pokok satu persatu (#1 hingga #6).";
            } else {
                document.getElementById('labelNamaInput').innerText = "LABEL / NAMA POKOK TUNGGAL:";
                document.getElementById('namaPokok').value = "Pokok_1";
                document.getElementById('btnSubmitScan').innerText = "POTONG & ANALISIS 1 POKOK";
                document.getElementById('dragHint').innerText = "✨ Tarik (Drag) 1 petak di atas kawasan pokok.";
                if (cropBoxes.length > 1) cropBoxes = [cropBoxes[0]];
            }
            updateBoxCounter();
            drawCanvas();
        }

        function undoLastBox() {
            if (cropBoxes.length > 0) {
                cropBoxes.pop();
                updateBoxCounter();
                drawCanvas();
            }
        }

        function resetAllBoxes() {
            cropBoxes = [];
            startX = undefined;
            endX = undefined;
            updateBoxCounter();
            drawCanvas();
        }

        function triggerUpload(e) {
            if(e.target.tagName !== 'CANVAS') {
                document.getElementById('cameraInput').click();
            }
        }

        function loadCanvasImage() {
            const file = cameraInput.files[0];
            if (file) {
                const reader = new FileReader();
                reader.onload = e => {
                    rawImage.onload = () => {
                        canvas.width = rawImage.width;
                        canvas.height = rawImage.height;
                        canvas.style.display = 'block';
                        document.getElementById('dragHint').style.display = 'block';
                        document.getElementById('cropControls').style.display = 'flex';
                        document.getElementById('uploadText').innerText = "Tukar Gambar";
                        resetAllBoxes();
                    };
                    rawImage.src = e.target.result;
                };
                reader.readAsDataURL(file);
            }
        }

        function drawCanvas() {
            if(!ctx || !rawImage.src) return;
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(rawImage, 0, 0);

            const lineW = Math.max(3, canvas.width * 0.005);
            const fontSize = Math.max(16, Math.round(canvas.width * 0.025));

            cropBoxes.forEach((box, idx) => {
                const color = BOX_COLORS[idx % BOX_COLORS.length];
                const x = (box.xmin / 100) * canvas.width;
                const y = (box.ymin / 100) * canvas.height;
                const w = ((box.xmax - box.xmin) / 100) * canvas.width;
                const h = ((box.ymax - box.ymin) / 100) * canvas.height;

                ctx.strokeStyle = color;
                ctx.lineWidth = lineW;
                ctx.setLineDash([]);
                ctx.strokeRect(x, y, w, h);

                ctx.fillStyle = color + '26';
                ctx.fillRect(x, y, w, h);

                const tagText = scanMode === 'batch' ? `Pokok #${idx + 1}` : 'Target';
                ctx.font = `bold ${fontSize}px Orbitron, sans-serif`;
                const textW = ctx.measureText(tagText).width + 14;
                const tagH = fontSize + 10;

                ctx.fillStyle = color;
                ctx.fillRect(x, Math.max(0, y - tagH), textW, tagH);

                ctx.fillStyle = '#050e0a';
                ctx.fillText(tagText, x + 7, Math.max(fontSize, y - 6));
            });

            if(isDragging && startX !== undefined && endX !== undefined) {
                const x = Math.min(startX, endX);
                const y = Math.min(startY, endY);
                const w = Math.abs(startX - endX);
                const h = Math.abs(startY - endY);

                ctx.strokeStyle = '#ffffff';
                ctx.lineWidth = lineW;
                ctx.setLineDash([8, 4]);
                ctx.strokeRect(x, y, w, h);

                ctx.fillStyle = 'rgba(255, 255, 255, 0.15)';
                ctx.fillRect(x, y, w, h);
            }
        }

        if(canvas) {
            function getPos(e) {
                const rect = canvas.getBoundingClientRect();
                const clientX = e.touches ? e.touches[0].clientX : e.clientX;
                const clientY = e.touches ? e.touches[0].clientY : e.clientY;
                const scaleX = canvas.width / rect.width;
                const scaleY = canvas.height / rect.height;
                return { x: (clientX - rect.left) * scaleX, y: (clientY - rect.top) * scaleY };
            }

            const startDrag = (e) => {
                if (e.cancelable) e.preventDefault();
                if (scanMode === 'batch' && cropBoxes.length >= 6) {
                    alert("Maksimum 6 petak pokok untuk satu imbasan! Tekan Undo atau Reset jika mahu ubah.");
                    return;
                }
                isDragging = true;
                const pos = getPos(e);
                startX = pos.x; startY = pos.y; endX = pos.x; endY = pos.y;
                drawCanvas();
            };

            const moveDrag = (e) => {
                if(!isDragging) return;
                if (e.cancelable) e.preventDefault();
                const pos = getPos(e);
                endX = pos.x; endY = pos.y;
                drawCanvas();
            };

            const stopDrag = () => {
                if(!isDragging) return;
                isDragging = false;
                const x1 = Math.min(startX, endX), y1 = Math.min(startY, endY);
                const x2 = Math.max(startX, endX), y2 = Math.max(startY, endY);

                if((x2 - x1) > 15 && (y2 - y1) > 15) {
                    const newBox = {
                        xmin: (x1 / canvas.width) * 100, ymin: (y1 / canvas.height) * 100,
                        xmax: (x2 / canvas.width) * 100, ymax: (y2 / canvas.height) * 100
                    };
                    if (scanMode === 'single') cropBoxes = [newBox];
                    else cropBoxes.push(newBox);
                    updateBoxCounter();
                }
                drawCanvas();
            };

            canvas.addEventListener('mousedown', startDrag);
            canvas.addEventListener('mousemove', moveDrag);
            canvas.addEventListener('mouseup', stopDrag);
            canvas.addEventListener('touchstart', startDrag, { passive: false });
            canvas.addEventListener('touchmove', moveDrag, { passive: false });
            canvas.addEventListener('touchend', stopDrag);
        }

        function renderSensorStrip(s) {
            if (!s) return '';
            return `
                <div class="sensor-strip">
                    <div class="sensor-chip"><span>SUHU UDARA</span><b>${s.air_temp} °C</b></div>
                    <div class="sensor-chip"><span>KELEMBAPAN</span><b>${s.air_hum} %</b></div>
                    <div class="sensor-chip"><span>SUHU AIR</span><b>${s.water_temp} °C</b></div>
                    <div class="sensor-chip"><span>EC</span><b>${s.ec} mS/cm</b></div>
                    <div class="sensor-chip"><span>TDS</span><b>${s.tds} ppm</b></div>
                </div>
            `;
        }

        async function uploadImage() {
            if(!cameraInput.files[0]) return alert("Sila muat naik atau tangkap gambar pokok terlebih dahulu!");
            if(cropBoxes.length === 0) return alert("Sila tarik (drag) sekurang-kurangnya 1 petak di atas pokok pada gambar sebelum analisis!");
            
            const btn = document.getElementById('btnSubmitScan');
            const oriText = btn.innerText;
            btn.innerText = "MEMOTONG & MENARIK DATA SENSOR...";
            btn.disabled = true;

            const formData = new FormData();
            formData.append('image', cameraInput.files[0]);
            formData.append('nama_pokok', namaPokok.value.trim() || 'Rak_A');
            formData.append('hari_ke', hariKe.value || 1);
            formData.append('scan_mode', scanMode);
            formData.append('boxes_json', JSON.stringify(cropBoxes));

            try {
                const res = await fetch('/upload', { method: 'POST', body: formData });
                const data = await res.json();
                const hud = document.getElementById('resultHud');

                if(data.error) {
                    alert("Ralat: " + data.error);
                } else if (data.mode === 'batch') {
                    let cardsHtml = '';
                    data.senarai_pokok.forEach(p => {
                        cardsHtml += `
                            <div class="batch-item">
                                <img src="/uploads/${p.nama_fail}?t=${Date.now()}">
                                <div style="color:#00ff88; font-family:'Orbitron'; font-size:13px; font-weight:bold;">${p.nama_pokok}</div>
                                <div style="font-size:13px;">Tinggi: <b style="color:#00e5ff;">${p.tinggi_cm} cm</b></div>
                                <div style="font-size:11px; color:#ffd166;">${p.peringkat}</div>
                                <div class="folder-badge">📁 uploads/${p.nama_fail}</div>
                            </div>
                        `;
                    });

                    hud.innerHTML = `
                        <div class="hud-row"><span class="hud-label">Jumlah Pokok Dipotong:</span><span class="hud-val">${data.jumlah_dikesan} Pokok (Day ${data.hari_ke})</span></div>
                        ${renderSensorStrip(data.sensor)}
                        <div style="margin-top:12px; text-align:center;">
                            <div style="font-size:12px; color:#8da399; margin-bottom:6px;">RINGKASAN PETAK MANUAL CROP:</div>
                            <img src="/uploads/${data.overview_img}?t=${Date.now()}" style="max-width:100%; max-height:280px; border-radius:8px; border:1px solid #00ff88;">
                        </div>
                        <div class="batch-grid">${cardsHtml}</div>
                    `;
                    hud.style.display = 'block';
                    hariKe.value = parseInt(data.hari_ke) + 1;
                    loadHistoryLogs();
                } else {
                    hud.innerHTML = `
                        <div class="hud-row"><span class="hud-label">Label Tanaman:</span><span class="hud-val">${data.nama_pokok}</span></div>
                        <div class="hud-row"><span class="hud-label">Hari Ke-:</span><span class="hud-val">Day ${data.hari_ke}</span></div>
                        <div class="hud-row"><span class="hud-label">Anggaran Tinggi Pokok:</span><span class="hud-val">${data.tinggi_cm} cm</span></div>
                        <div class="hud-row"><span class="hud-label">Peringkat Tumbesaran:</span><span class="hud-val" style="color:#ffd166;">${data.peringkat_tumbesaran}</span></div>
                        ${renderSensorStrip(data.sensor)}
                        <div class="hud-row"><span class="hud-label">Lokasi Folder:</span><span class="hud-val" style="font-size:11px; color:#00ff88; word-break:break-all; text-align:right;">uploads/${data.nama_fail}</span></div>
                        <div style="margin-top:12px; text-align:center;">
                            <div style="font-size:12px; color:#8da399; margin-bottom:6px;">HASIL MANUAL CROP & DETECTION:</div>
                            <img src="/uploads/${data.nama_fail}?t=${Date.now()}" style="max-width:100%; max-height:260px; border-radius:8px; border:1px solid #00ff88;">
                        </div>
                    `;
                    hud.style.display = 'block';
                    hariKe.value = parseInt(data.hari_ke) + 1;
                    loadHistoryLogs();
                }
            } catch (err) {
                alert("Gagal berhubung dengan pelayan.");
            } finally {
                btn.innerText = oriText;
                btn.disabled = false;
            }
        }

        function toggleAuth(type) {
            document.getElementById('formLogin').style.display = type === 'login' ? 'block' : 'none';
            document.getElementById('formRegister').style.display = type === 'register' ? 'block' : 'none';
            document.getElementById('btnTabLogin').classList.toggle('active', type === 'login');
            document.getElementById('btnTabRegister').classList.toggle('active', type === 'register');
        }

        async function handleLogin(e) {
            e.preventDefault();
            const res = await fetch('/login', {
                method: 'POST',
                headers: {'Content-Type':'application/json'},
                body: JSON.stringify({ username: loginUsername.value, password: loginPassword.value })
            });
            const data = await res.json();
            if(data.status === 'success') location.reload(); else alert(data.message);
        }

        async function handleRegister(e) {
            e.preventDefault();
            const res = await fetch('/register', {
                method: 'POST',
                headers: {'Content-Type':'application/json'},
                body: JSON.stringify({ username: regUsername.value, password: regPassword.value })
            });
            const data = await res.json();
            if(data.status === 'success') { alert("Pendaftaran akaun berjaya!"); toggleAuth('login'); } else alert(data.message);
        }

        function switchTab(tabId, btn) {
            document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
            document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
            document.getElementById(tabId).classList.add('active');
            btn.classList.add('active');
            if(tabId === 'historyTab') loadHistoryLogs();
        }

        let chartInstanceLine = null;
        let chartInstanceBar = null;
        let chartInstanceDonut = null;
        let cacheData = [];

        async function loadGrowthData() {
            try {
                const res = await fetch('/api/rekod');
                cacheData = await res.json();

                const select = document.getElementById('selectPokok');
                select.innerHTML = '';

                const senaraiNama = [...new Set(cacheData.map(item => item.nama_pokok))];

                if(senaraiNama.length === 0) {
                    select.innerHTML = '<option>Tiada Tanaman Dikesan</option>';
                    document.getElementById('growthSummary').innerHTML = '<p style="color:#8da399; font-size:13px;">Belum ada rekod. Sila imbas tanaman di Tab 1.</p>';
                    return;
                }

                senaraiNama.forEach(nama => {
                    const opt = document.createElement('option');
                    opt.value = nama;
                    opt.textContent = nama;
                    select.appendChild(opt);
                });

                renderLineChart();
                renderBarChart(senaraiNama);
                renderDonutChart();
            } catch(e) {
                console.error(e);
            }
        }

        function renderLineChart() {
            const selectedNama = document.getElementById('selectPokok').value;
            const filtered = cacheData
                .filter(item => item.nama_pokok === selectedNama)
                .sort((a, b) => a.hari_ke - b.hari_ke);

            const labels = filtered.map(i => 'Day ' + i.hari_ke);
            const heights = filtered.map(i => i.tinggi_cm);

            const ctxChart = document.getElementById('lineChart').getContext('2d');
            if(chartInstanceLine) chartInstanceLine.destroy();

            chartInstanceLine = new Chart(ctxChart, {
                type: 'line',
                data: {
                    labels: labels,
                    datasets: [{
                        label: 'Tinggi (cm)',
                        data: heights,
                        borderColor: '#00ff88',
                        backgroundColor: 'rgba(0, 255, 136, 0.15)',
                        fill: true,
                        tension: 0.3,
                        pointBackgroundColor: '#00e5ff',
                        pointRadius: 6
                    }]
                },
                options: {
                    responsive: true,
                    scales: {
                        x: { ticks: { color: '#8da399' } },
                        y: { ticks: { color: '#00ff88' }, title: { display: true, text: 'cm', color: '#00ff88' } }
                    },
                    plugins: { legend: { display: false } }
                }
            });

            if(filtered.length > 0) {
                const awal = filtered[0].tinggi_cm;
                const akhir = filtered[filtered.length - 1].tinggi_cm;
                const beza = (akhir - awal).toFixed(2);
                const latest = filtered[filtered.length - 1];
                document.getElementById('growthSummary').innerHTML = `
                    <p style="color:#00e5ff; font-weight:bold;">📊 Analisis Pertumbuhan [${selectedNama}]:</p>
                    <p style="font-size:13px; color:#e0f2fe; margin-top:4px;">
                        • Tinggi Awal (Day ${filtered[0].hari_ke}): <b>${awal} cm</b><br>
                        • Tinggi Terkini (Day ${latest.hari_ke}): <b>${akhir} cm</b><br>
                        • Pertumbuhan Bersih: <b style="color:#00ff88;">+${beza} cm</b><br>
                        • Sensor Terkini (Day ${latest.hari_ke}): <b>Air ${latest.air_temp}°C | Hum ${latest.air_hum}% | Water ${latest.water_temp}°C | EC ${latest.ec} | TDS ${latest.tds} ppm</b>
                    </p>
                `;
            }
        }

        function renderBarChart(senaraiNama) {
            const latestHeights = senaraiNama.map(nama => {
                const records = cacheData.filter(i => i.nama_pokok === nama).sort((a, b) => b.hari_ke - a.hari_ke);
                return records.length > 0 ? records[0].tinggi_cm : 0;
            });

            const ctxChart = document.getElementById('barChart').getContext('2d');
            if(chartInstanceBar) chartInstanceBar.destroy();

            chartInstanceBar = new Chart(ctxChart, {
                type: 'bar',
                data: {
                    labels: senaraiNama,
                    datasets: [{
                        label: 'Tinggi Terkini (cm)',
                        data: latestHeights,
                        backgroundColor: 'rgba(0, 229, 255, 0.6)',
                        borderColor: '#00e5ff',
                        borderWidth: 1
                    }]
                },
                options: {
                    responsive: true,
                    scales: {
                        x: { ticks: { color: '#8da399' } },
                        y: { ticks: { color: '#00ff88' } }
                    },
                    plugins: { legend: { display: false } }
                }
            });
        }

        function renderDonutChart() {
            let tunas = 0, membesar = 0, matang = 0;
            const senaraiNama = [...new Set(cacheData.map(item => item.nama_pokok))];
            
            senaraiNama.forEach(nama => {
                const records = cacheData.filter(i => i.nama_pokok === nama).sort((a, b) => b.hari_ke - a.hari_ke);
                if(records.length > 0) {
                    const p = records[0].peringkat;
                    if(p.includes("Seedling")) tunas++;
                    else if(p.includes("Vegetative")) membesar++;
                    else matang++;
                }
            });

            const ctxChart = document.getElementById('donutChart').getContext('2d');
            if(chartInstanceDonut) chartInstanceDonut.destroy();

            chartInstanceDonut = new Chart(ctxChart, {
                type: 'doughnut',
                data: {
                    labels: ['Tunas', 'Membesar', 'Matang'],
                    datasets: [{
                        data: [tunas, membesar, matang],
                        backgroundColor: ['#ffc107', '#00ff88', '#00e5ff']
                    }]
                },
                options: {
                    responsive: true,
                    plugins: { legend: { labels: { color: '#e0f2fe', font: { size: 10 } } } }
                }
            });
        }

        async function loadHistoryLogs() {
            const container = document.getElementById('historyContainer');
            if(!container) return;
            try {
                const res = await fetch('/api/rekod');
                const data = await res.json();
                
                if(data.length === 0) {
                    container.innerHTML = '<p style="color:#8da399;">Tiada rekod disimpan lagi. Sila pastikan anda telah log masuk.</p>';
                    return;
                }

                let html = '';
                data.forEach(r => {
                    html += `
                        <div class="card">
                            <div style="display:flex; align-items:center; gap:12px;">
                                <img src="/uploads/${r.nama_fail}">
                                <div>
                                    <div style="color:#00e5ff; font-weight:bold; font-family:'Orbitron';">${r.nama_pokok} (Day ${r.hari_ke})</div>
                                    <div style="font-size:13px;">Tinggi: <b style="color:#00ff88">${r.tinggi_cm} cm</b> • <span style="color:#ffd166; font-size:11px;">${r.peringkat}</span></div>
                                    <div class="sensor-mini">🌡️ Udara: ${r.air_temp}°C | 💧 Hum: ${r.air_hum}% | 🌊 Air: ${r.water_temp}°C | ⚡ EC: ${r.ec} | 🧪 TDS: ${r.tds} ppm</div><br>
                                    <div class="folder-badge">📁 uploads/${r.nama_fail}</div>
                                </div>
                            </div>
                            <button class="btn-delete" onclick="padamRekod(${r.id})">Padam</button>
                        </div>
                    `;
                });
                container.innerHTML = html;
            } catch(e) {
                container.innerHTML = '<p style="color:red;">Gagal memuatkan rekod.</p>';
            }
        }

        async function padamRekod(id) {
            if(confirm("Padam rekod dan fail gambar ini daripada folder?")) {
                await fetch('/padam/' + id, { method: 'DELETE' });
                loadHistoryLogs();
            }
        }
    </script>
</body>
</html>
"""

# ----------------- ROUTE AUTENTIKASI -----------------
@app.route('/register', methods=['POST'])
def register():
    data = request.get_json()
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'pokok.db'))
    cursor = conn.cursor()
    try:
        cursor.execute("INSERT INTO pengguna (username, password) VALUES (?, ?)", 
                       (data['username'].strip(), generate_password_hash(data['password'].strip())))
        conn.commit()
        return jsonify({'status': 'success'})
    except sqlite3.IntegrityError:
        return jsonify({'status': 'error', 'message': 'Username telah wujud!'}), 400
    finally:
        conn.close()

@app.route('/login', methods=['POST'])
def login():
    data = request.get_json()
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'pokok.db'))
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, password FROM pengguna WHERE username = ?", (data['username'].strip(),))
    user = cursor.fetchone()
    conn.close()

    if user and check_password_hash(user[2], data['password'].strip()):
        session['user_id'] = user[0]
        session['username'] = user[1]
        return jsonify({'status': 'success'})
    return jsonify({'status': 'error', 'message': 'ID atau kata laluan salah!'}), 401

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home'))

@app.route('/')
def home():
    return render_template_string(HTML_PAGE)

@app.route('/uploads/<path:filename>')
def tampilkan_gambar(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/api/rekod')
def api_rekod():
    if 'user_id' not in session: 
        return jsonify([])
    try:
        conn = sqlite3.connect(os.path.join(BASE_DIR, 'pokok.db'))
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, nama_pokok, hari_ke, jenis_pokok, tinggi_cm, peringkat, nama_fail, 
                   air_temp, air_hum, water_temp, ec, tds, tarikh 
            FROM rekod_pokok 
            WHERE user_id = ? 
            ORDER BY id DESC
        """, (session['user_id'],))
        rows = cursor.fetchall()
        conn.close()
        return jsonify([{
            'id': r[0], 
            'nama_pokok': r[1], 
            'hari_ke': r[2], 
            'tinggi_cm': r[4], 
            'peringkat': r[5], 
            'nama_fail': r[6],
            'air_temp': r[7] or 0,
            'air_hum': r[8] or 0,
            'water_temp': r[9] or 0,
            'ec': r[10] or 0,
            'tds': r[11] or 0,
            'tarikh': r[12]
        } for r in rows])
    except Exception as e:
        print(f"❌ Ralat SQLite API: {str(e)}")
        return jsonify([])

@app.route('/padam/<int:rekod_id>', methods=['DELETE'])
def padam_rekod(rekod_id):
    if 'user_id' not in session: 
        return jsonify({'status': 'error'}), 401
    conn = sqlite3.connect(os.path.join(BASE_DIR, 'pokok.db'))
    cursor = conn.cursor()
    
    cursor.execute("SELECT nama_fail FROM rekod_pokok WHERE id = ? AND user_id = ?", (rekod_id, session['user_id']))
    row = cursor.fetchone()
    if row and row[0]:
        full_file_path = os.path.join(app.config['UPLOAD_FOLDER'], row[0].replace('/', os.sep))
        if os.path.exists(full_file_path):
            os.remove(full_file_path)

    cursor.execute("DELETE FROM rekod_pokok WHERE id = ? AND user_id = ?", (rekod_id, session['user_id']))
    conn.commit()
    conn.close()
    return jsonify({'status': 'success'})

# ----------------- UPLOAD (MULTI-BOX MANUAL CROP & SINGLE MANUAL CROP) -----------------
@app.route('/upload', methods=['POST'])
def upload_image():
    if 'user_id' not in session:
        return jsonify({'error': 'Sila log masuk terlebih dahulu'}), 401

    if 'image' not in request.files:
        return jsonify({'error': 'Tiada imej dimuat naik'}), 400

    file = request.files['image']
    nama_asas = request.form.get('nama_pokok', 'Rak_A').strip() or 'Rak_A'
    scan_mode = request.form.get('scan_mode', 'batch')
    
    try: 
        hari_ke = int(request.form.get('hari_ke', 1))
    except ValueError: 
        hari_ke = 1

    try:
        boxes_list = json.loads(request.form.get('boxes_json', '[]'))
    except Exception:
        boxes_list = []

    if not boxes_list:
        return jsonify({'error': 'Tiada petak pilihan diterima. Sila tarik petak pada gambar.'}), 400

    # Tarik data sensor terkini daripada ThingSpeak (ESP32) serentak semasa imbasan
    sensor_data = get_thingspeak_sensor()

    temp_filename = f"temp_{uuid.uuid4().hex[:8]}.jpg"
    temp_path = os.path.join(app.config['UPLOAD_FOLDER'], temp_filename)
    file.save(temp_path)

    img = cv2.imread(temp_path)
    if img is None:
        return jsonify({'error': 'Fail gambar tidak sah.'}), 400

    h_orig, w_orig, _ = img.shape
    img_overview = img.copy()

    # ---------------- MOD MULTI-CROP (1-6 POKOK SERENTAK) ----------------
    if scan_mode == 'batch':
        folder_rak = secure_filename(nama_asas) or 'Rak_A'
        overview_dir = os.path.join(app.config['UPLOAD_FOLDER'], folder_rak, f"Day_{hari_ke}")
        os.makedirs(overview_dir, exist_ok=True)

        conn = sqlite3.connect(os.path.join(BASE_DIR, 'pokok.db'))
        cursor = conn.cursor()

        rekod_dicipta = []
        for idx, box in enumerate(boxes_list[:6], start=1):
            x1 = int((float(box['xmin']) / 100.0) * w_orig)
            y1 = int((float(box['ymin']) / 100.0) * h_orig)
            x2 = int((float(box['xmax']) / 100.0) * w_orig)
            y2 = int((float(box['ymax']) / 100.0) * h_orig)

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_orig, x2), min(h_orig, y2)

            if (x2 - x1) < 15 or (y2 - y1) < 15:
                continue

            img_cropped = img[y1:y2, x1:x2]
            h_crop = y2 - y1

            nama_individu = f"{nama_asas}_Pokok_{idx}"
            folder_pokok = secure_filename(nama_individu)
            folder_hari = f"Day_{hari_ke}"
            plant_day_dir = os.path.join(app.config['UPLOAD_FOLDER'], folder_pokok, folder_hari)
            os.makedirs(plant_day_dir, exist_ok=True)

            crop_filename = f"{uuid.uuid4().hex[:8]}_pokok{idx}.jpg"
            crop_filepath = os.path.join(plant_day_dir, crop_filename)
            cv2.imwrite(crop_filepath, img_cropped)

            tinggi_cm = analisis_imej_dinamik(crop_filepath, h_crop, h_orig, skala_jarak=35.0)
            peringkat = tentukan_peringkat(tinggi_cm)

            cv2.rectangle(img_overview, (x1, y1), (x2, y2), (0, 255, 136), 3)
            cv2.putText(img_overview, f"#{idx}: {tinggi_cm}cm", (x1, max(y1 - 8, 22)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 136), 2)

            db_relative_path = f"{folder_pokok}/{folder_hari}/{crop_filename}"

            cursor.execute("""
                INSERT INTO rekod_pokok 
                (user_id, nama_pokok, hari_ke, jenis_pokok, tinggi_cm, peringkat, nama_fail, air_temp, air_hum, water_temp, ec, tds)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session['user_id'], nama_individu, hari_ke, 'Hidroponik', tinggi_cm, peringkat, db_relative_path,
                sensor_data['air_temp'], sensor_data['air_hum'], sensor_data['water_temp'], sensor_data['ec'], sensor_data['tds']
            ))

            rekod_dicipta.append({
                'nama_pokok': nama_individu,
                'tinggi_cm': tinggi_cm,
                'peringkat': peringkat,
                'nama_fail': db_relative_path
            })

        conn.commit()
        conn.close()

        if os.path.exists(temp_path):
            os.remove(temp_path)

        overview_filename = f"Overview_{uuid.uuid4().hex[:6]}.jpg"
        cv2.imwrite(os.path.join(overview_dir, overview_filename), img_overview)
        overview_rel_path = f"{folder_rak}/Day_{hari_ke}/{overview_filename}"

        return jsonify({
            'status': 'success',
            'mode': 'batch',
            'hari_ke': hari_ke,
            'jumlah_dikesan': len(rekod_dicipta),
            'overview_img': overview_rel_path,
            'senarai_pokok': rekod_dicipta,
            'sensor': sensor_data
        })

    # ---------------- MOD TUNGGAL (1 POKOK MANUAL CROP) ----------------
    box = boxes_list[0]
    x1 = max(0, int((float(box['xmin']) / 100.0) * w_orig))
    y1 = max(0, int((float(box['ymin']) / 100.0) * h_orig))
    x2 = min(w_orig, int((float(box['xmax']) / 100.0) * w_orig))
    y2 = min(h_orig, int((float(box['ymax']) / 100.0) * h_orig))

    img_cropped = img[y1:y2, x1:x2]
    h_crop = y2 - y1

    if os.path.exists(temp_path):
        os.remove(temp_path)

    folder_pokok = secure_filename(nama_asas) or 'Tanaman_1'
    folder_hari = f"Day_{hari_ke}"
    plant_day_dir = os.path.join(app.config['UPLOAD_FOLDER'], folder_pokok, folder_hari)
    os.makedirs(plant_day_dir, exist_ok=True)

    original_filename = secure_filename(file.filename) or 'capture.jpg'
    unique_filename = f"{uuid.uuid4().hex[:8]}_{original_filename}"
    filepath = os.path.join(plant_day_dir, unique_filename)
    cv2.imwrite(filepath, img_cropped)

    db_relative_path = f"{folder_pokok}/{folder_hari}/{unique_filename}"

    tinggi_cm = analisis_imej_dinamik(filepath, h_crop, h_orig, skala_jarak=28.0)
    peringkat = tentukan_peringkat(tinggi_cm)

    conn = sqlite3.connect(os.path.join(BASE_DIR, 'pokok.db'))
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO rekod_pokok 
        (user_id, nama_pokok, hari_ke, jenis_pokok, tinggi_cm, peringkat, nama_fail, air_temp, air_hum, water_temp, ec, tds)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        session['user_id'], nama_asas, hari_ke, 'Tanaman', tinggi_cm, peringkat, db_relative_path,
        sensor_data['air_temp'], sensor_data['air_hum'], sensor_data['water_temp'], sensor_data['ec'], sensor_data['tds']
    ))
    conn.commit()
    conn.close()

    return jsonify({
        'status': 'success',
        'mode': 'single',
        'nama_pokok': nama_asas,
        'hari_ke': hari_ke,
        'tinggi_cm': tinggi_cm,
        'peringkat_tumbesaran': peringkat,
        'nama_fail': db_relative_path,
        'sensor': sensor_data
    })

if __name__ == '__main__':
    active_port = int(os.environ.get('PORT', PORT))
    app.run(host='0.0.0.0', port=active_port, debug=True)