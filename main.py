# =====================================
# FASTAPI SERVER UNTUK PREDIKSI BARANG HILANG (DENGAN SUPER-KATEGORI)
# =====================================
# CORS: Diaktifkan untuk Vercel
# Output: JSON dengan top1, top3, super_category, dan ringkasan teks
# Mapping super-kategori berdasarkan daftar: Elektronik, Aksesoris, dll.
# =====================================

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
from pathlib import Path
import uvicorn
from typing import Dict, Any, List
import warnings
warnings.filterwarnings('ignore')

# =====================================
# KONFIGURASI PATH
# =====================================
MODEL_PATH = os.getenv('MODEL_PATH', 'best_model.keras')
CLASS_NAMES_PATH = os.getenv('CLASS_NAMES_PATH', 'class_names.txt')
DATASET_PATH = os.getenv('DATASET_PATH', 'dataset_lost_found_kampus')

# Parameter model
IMG_SIZE = (224, 224)

# =====================================
# GLOBAL VARIABLES
# =====================================
app = FastAPI(title="API Klasifikasi Barang Hilang Kampus", version="1.0.0")

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
class_names = None
num_classes = 0

# Konfigurasi kelas prioritas
CLASS_FREQUENCIES = {
    'ponsel': 0.25, 'dompet': 0.15, 'kunci_mobil': 0.07, 'kunci_motor': 0.05,
    'tas_ransel': 0.08, 'kartu_identitas': 0.05, 'kartu_mahasiswa': 0.04,
    'buku': 0.04, 'laptop': 0.03, 'kamera': 0.02, 'tas_tangan': 0.02,
    'tas_gym': 0.02, 'jaket': 0.02, 'helm': 0.02, 'jam_tangan': 0.01,
    'cincin': 0.001, 'payung': 0.002, 'flashdisk_usb': 0.001, 'kacamata': 0.003,
    'charger_kabel': 0.002, 'sepatu': 0.001, 'sweater_hoodie': 0.001,
}

RARE_CLASSES = [
    'cincin', 'payung', 'flashdisk_usb', 'kacamata',
    'charger_kabel', 'sepatu', 'sweater_hoodie'
]
CONFIDENCE_THRESHOLD = 0.70

# =====================================
# MAPPING SUPER-KATEGORI (Berdasarkan Daftar Kamu)
# =====================================
SUPER_CATEGORY_MAPPING = {
    # Elektronik
    'ponsel': 'Elektronik',
    'laptop': 'Elektronik',
    'tablet': 'Elektronik',
    'powerbank': 'Elektronik',
    'charger_kabel': 'Elektronik',
    'smartwatch': 'Elektronik',
    'earphone_headset': 'Elektronik',
    'flashdisk_usb': 'Elektronik',
    'kamera': 'Elektronik',
    'calculator': 'Elektronik',
    
    # Aksesoris
    'jam_tangan': 'Aksesoris',
    'kacamata': 'Aksesoris',
    'cincin': 'Aksesoris',
    'kalung': 'Aksesoris',
    'aksesoris_perhiasan': 'Aksesoris',
    
    # Pakaian
    'jaket': 'Pakaian',
    'sweater_hoodie': 'Pakaian',
    'topi': 'Pakaian',
    'sandal': 'Pakaian',
    'sepatu': 'Pakaian',
    'sepatu_olahraga': 'Pakaian',
    
    # Tas & Dompet
    'tas_ransel': 'Tas & Dompet',
    'tas_tangan': 'Tas & Dompet',
    'tas_gym': 'Tas & Dompet',
    'dompet': 'Tas & Dompet',
    
    # Buku & Alat Tulis
    'buku': 'Buku & Alat Tulis',
    'notebook_catatan': 'Buku & Alat Tulis',
    'pensil_case': 'Buku & Alat Tulis',
    
    # Kendaran
    'kunci_mobil': 'Kendaran',
    'kunci_motor': 'Kendaran',
    'helm': 'Kendaran',
    'kartu_parkir': 'Kendaran',
    
    # Dokumen
    'kartu_identitas': 'Dokumen',
    'kartu_mahasiswa': 'Dokumen',
    'dokumen_kertas': 'Dokumen',
    'folder_map': 'Dokumen',
    
    # Perhiasan
    'aksesoris_perhiasan': 'Perhiasan',  # Sudah di Aksesoris, tapi prioritas Perhiasan jika spesifik
    
    # Alat Olahraga
    'bola': 'Alat Olahraga',
    'botol_minum': 'Alat Olahraga',
    'botol_sport': 'Alat Olahraga',
    'raket': 'Alat Olahraga',
    'payung': 'Alat Olahraga',  # Bisa olahraga outdoor
    
    # Lainnya (fallback)
    'lainnya': 'Lainnya',
}

def get_super_category(predicted_class: str) -> str:
    """Mapping kelas prediksi ke super-kategori"""
    return SUPER_CATEGORY_MAPPING.get(predicted_class.lower(), 'Lainnya')

# =====================================
# FUNGSI REKONSTRUKSI CLASS NAMES
# =====================================
def load_class_names() -> List[str]:
    global class_names, num_classes
    
    if os.path.exists(CLASS_NAMES_PATH):
        try:
            with open(CLASS_NAMES_PATH, 'r') as f:
                class_names = [line.strip() for line in f.readlines()]
            num_classes = len(class_names)
            print(f"Class names loaded from file: {class_names}")
            return class_names
        except Exception as e:
            print(f"Failed to load class names from file: {e}")

    if os.path.exists(DATASET_PATH):
        try:
            data_dir = Path(DATASET_PATH)
            class_names = [item.name for item in data_dir.iterdir() if item.is_dir()]
            class_names.sort()
            num_classes = len(class_names)
            print(f"Class names reconstructed from dataset: {class_names}")
            
            with open(CLASS_NAMES_PATH, 'w') as f:
                for name in class_names:
                    f.write(f"{name}\n")
            print(f"Class names saved to: {CLASS_NAMES_PATH}")
            return class_names
        except Exception as e:
            print(f"Failed to reconstruct from dataset: {e}")

    default_classes = [
        'ponsel', 'dompet', 'kunci_mobil', 'kunci_motor', 'tas_ransel', 'kartu_identitas',
        'kartu_mahasiswa', 'buku', 'laptop', 'kamera', 'tas_tangan', 'tas_gym',
        'jaket', 'helm', 'jam_tangan', 'cincin', 'payung', 'flashdisk_usb',
        'kacamata', 'charger_kabel', 'sepatu', 'sweater_hoodie'
    ]
    class_names = default_classes
    num_classes = len(class_names)
    print(f"Using default class names: {class_names}")
    return class_names

def update_rare_classes():
    global RARE_CLASSES
    RARE_CLASSES = [cls for cls in RARE_CLASSES if cls in class_names]

# =====================================
# FUNGSI PREDIKSI (Update dengan Super-Kategori)
# =====================================
def predict_image(image_bytes: bytes) -> Dict[str, Any]:
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        img = img.resize(IMG_SIZE)
        img_array = np.array(img)
        img_array = np.expand_dims(img_array, 0)

        img_array = tf.keras.applications.efficientnet_v2.preprocess_input(img_array)

        predictions = model.predict(img_array, verbose=0)

        top3_indices = np.argsort(predictions[0])[::-1][:3]

        results = {'top1': {}, 'top3': [], 'warning': None}

        predicted_class_index = top3_indices[0]
        predicted_class = class_names[predicted_class_index]
        confidence = float(predictions[0][predicted_class_index])

        is_rare = predicted_class in RARE_CLASSES
        low_confidence = confidence < CONFIDENCE_THRESHOLD

        if is_rare and low_confidence:
            results['warning'] = (
                f"Prediksi '{predicted_class}' memiliki confidence rendah ({confidence:.2%}). "
                f"Item ini jarang hilang. Silakan periksa prediksi alternatif atau pilih manual."
            )

        results['top1'] = {
            'class': predicted_class,
            'confidence': confidence,
            'is_rare': is_rare,
            'reliable': not (is_rare and low_confidence)
        }

        # Tambah Super-Kategori
        super_category = get_super_category(predicted_class)
        results['super_category'] = super_category

        # Top 3 details
        for i, idx in enumerate(top3_indices):
            class_name = class_names[idx]
            conf = float(predictions[0][idx])
            freq = CLASS_FREQUENCIES.get(class_name, 0.01)
            is_rare_item = class_name in RARE_CLASSES

            results['top3'].append({
                'rank': i + 1,
                'class': class_name,
                'confidence': conf,
                'frequency': freq,
                'is_rare': is_rare_item
            })

        # Update Ringkasan dengan Super-Kategori
        results['probabilities_description'] = f"Probabilitas {confidence*100:.0f}% = '{predicted_class}' ({super_category})"
        if len(top3_indices) > 1:
            second_conf = float(predictions[0][top3_indices[1]])
            second_class = class_names[top3_indices[1]]
            second_super = get_super_category(second_class)
            results['probabilities_description'] += f", Probabilitas {second_conf*100:.0f}% = '{second_class}' ({second_super})"

        return results

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error in prediction: {str(e)}")

# =====================================
# STARTUP EVENT
# =====================================
@app.on_event("startup")
async def startup_event():
    global model, class_names, num_classes
    
    load_class_names()
    update_rare_classes()
    
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Model loaded successfully from: {MODEL_PATH}")
        print(f"Number of classes: {num_classes}")
        print("Server ready!")
    except Exception as e:
        print(f"Failed to load model: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")

# =====================================
# ENDPOINTS
# =====================================

@app.get("/")
async def root():
    return {"message": "API Klasifikasi Barang Hilang Kampus", "status": "ready", "classes": class_names}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    # Lenient check: Allow None content_type (infer dari ekstensi), tapi validasi jika ada
    content_type = file.content_type
    if content_type and not content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail=f"File must be an image. Got content_type: {content_type}")
    # Jika None, asumsikan OK (dari ekstensi filename)
    
    image_bytes = await file.read()
    
    results = predict_image(image_bytes)
    
    return JSONResponse(content=results)

# =====================================
# RUN SERVER
# =====================================
if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)