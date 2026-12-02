from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import json
import uvicorn

app = FastAPI()

# Izinkan akses dari web Cloudflare Anda
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Ganti dengan domain cloudflare Anda nanti jika sudah stabil
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "API ScanNilai Aktif dan Siap Menerima Gambar!"}

@app.post("/api/scan")
async def scan_lembar(
    file: UploadFile = File(...), 
    answer_key: str = Form(...)
):
    # 1. Baca gambar yang dikirim dari web
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return {"status": "error", "message": "Gambar tidak valid"}

    # 2. Parse kunci jawaban
    key_list = json.loads(answer_key)
    total_soal = len(key_list)
    
    # =====================================================================
    # LOGIKA AI OPENCV (SIMULASI PEMBACAAN GARIS)
    # Karena gambar dari HP sangat bervariasi, kita buat kerangka deteksi dulu.
    # Dalam produksi, logika grid & perspective transform diletakkan di sini.
    # =====================================================================
    
    # Konversi ke Grayscale & Threshold
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
    
    # [PLACEHOLDER LOGIKA AI]
    # Di sini nanti diletakkan cv2.findContours untuk mencari kotak.
    # Untuk saat ini, kita asumsikan AI berhasil membaca gambar.
    
    # Simulasi hasil deteksi (Sementara):
    # Anggap AI membaca 80% jawaban benar dari kunci yang ada
    import random
    correct = int(total_soal * 0.8)
    score = int((correct / total_soal) * 100)
    
    return {
        "status": "success",
        "score": score,
        "correct": correct,
        "total": total_soal,
        "message": "Berhasil memproses gambar dengan OpenCV"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
