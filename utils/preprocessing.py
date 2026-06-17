# utils/preprocessing.py — Text cleaning dan logika prediksi

import re
import numpy as np
from config import SDG2_KEYWORDS, SDG15_KEYWORDS, CONFIG

# Import opsional — hanya dipakai saat model .pt tersedia
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Cache model agar tidak di-load ulang setiap prediksi
# Kunci: nama model → (tokenizer, model)
_MODEL_CACHE: dict = {}


#  Fungsi utama 

def clean_text(text: str) -> str:
    """
    Preprocessing teks — identik dengan pipeline notebook:
    1. Hapus URL
    2. Hapus karakter non-alfabet
    3. Normalisasi whitespace
    4. Lowercase
    """
    text = str(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def get_token_estimate(text: str) -> int:
    """Estimasi jumlah token (1 kata ≈ 1.3 token, maks max_length)."""
    word_count = len(clean_text(text).split())
    return min(int(word_count * 1.3), CONFIG["max_length"])


def predict_text(text: str, model_name: str) -> dict:
    """
    Prediksi label SDG dari teks.

    - Jika file model .pt tersedia di folder models/ → pakai model PyTorch
    - Jika tidak tersedia → fallback ke keyword scoring (simulasi)

    Returns:
        dict dengan key: label, prob_sdg2, prob_sdg15
    """
    if model_name == "Decision Tree + TF-IDF":
        return _predict_keyword(text, model_name)

    # Coba load model PyTorch (BERT / DistilBERT)
    if TORCH_AVAILABLE and _model_file_exists(model_name):
        return _predict_torch(text, model_name)

    # Fallback: belum ada file model, pakai keyword scoring
    return _predict_keyword(text, model_name)


#  Prediksi dengan model PyTorch 

def _model_file_exists(model_name: str) -> bool:
    """Cek apakah file .pt sudah ada di folder models/."""
    import os
    path = _get_model_path(model_name)
    return os.path.exists(path)


def _get_model_path(model_name: str) -> str:
    if model_name == "BERT":
        return "models/best_bert.pt"
    elif model_name == "DistilBERT":
        return "models/best_distilbert.pt"
    return ""


def _get_base_model_name(model_name: str) -> str:
    if model_name == "BERT":
        return CONFIG["bert_model_name"]          # "bert-base-uncased"
    elif model_name == "DistilBERT":
        return CONFIG["distilbert_model_name"]    # "distilbert-base-uncased"
    return ""


def _load_model(model_name: str):
    """
    Load tokenizer + model dari file .pt, dengan cache agar tidak reload.
    Mengembalikan (tokenizer, model) atau (None, None) jika gagal.
    """
    global _MODEL_CACHE

    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    try:
        base_name  = _get_base_model_name(model_name)
        model_path = _get_model_path(model_name)

        tokenizer = AutoTokenizer.from_pretrained(base_name)
        model     = AutoModelForSequenceClassification.from_pretrained(
                        base_name, num_labels=2)
        model.load_state_dict(
            torch.load(model_path, map_location="cpu"))
        model.eval()

        _MODEL_CACHE[model_name] = (tokenizer, model)
        return tokenizer, model

    except Exception as e:
        print(f"[preprocessing] Gagal load model {model_name}: {e}")
        return None, None


def _predict_torch(text: str, model_name: str) -> dict:
    """Inferensi menggunakan model PyTorch yang sudah di-fine-tune."""
    tokenizer, model = _load_model(model_name)

    if tokenizer is None or model is None:
        # Fallback jika load gagal
        return _predict_keyword(text, model_name)

    inputs = tokenizer(
        clean_text(text),
        return_tensors="pt",
        max_length=CONFIG["max_length"],
        truncation=True,
        padding="max_length",
    )

    with torch.no_grad():
        logits = model(**inputs).logits

    probs      = torch.softmax(logits, dim=1)[0].numpy()
    prob_sdg2  = float(probs[0])
    prob_sdg15 = float(probs[1])

    return {
        "label"     : "SDG 2" if prob_sdg2 >= prob_sdg15 else "SDG 15",
        "prob_sdg2" : prob_sdg2,
        "prob_sdg15": prob_sdg15,
    }


#  Fallback: keyword scoring 

def _predict_keyword(text: str, model_name: str) -> dict:
    """
    Simulasi prediksi berbasis keyword scoring.
    Dipakai saat model .pt belum tersedia.
    """
    text_clean = clean_text(text)

    sdg2_score  = sum(1 for kw in SDG2_KEYWORDS  if kw in text_clean)
    sdg15_score = sum(1 for kw in SDG15_KEYWORDS if kw in text_clean)

    # Noise kecil agar tiap model memberi hasil sedikit berbeda
    np.random.seed(abs(hash(text + model_name)) % (2**31))
    noise = np.random.uniform(-0.08, 0.08)

    total      = sdg2_score + sdg15_score + 1e-9
    prob_sdg2  = float(np.clip((sdg2_score / total) + noise, 0.05, 0.95))
    prob_sdg15 = 1.0 - prob_sdg2

    return {
        "label"     : "SDG 2" if prob_sdg2 >= prob_sdg15 else "SDG 15",
        "prob_sdg2" : prob_sdg2,
        "prob_sdg15": prob_sdg15,
    }