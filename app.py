# app.py — Entry point dashboard. Hanya berisi: config, sidebar, routing.
# Jalankan: streamlit run app.py


import streamlit as st

from config import GLOBAL_CSS, CONFIG
from utils.data_loader import load_results, load_training_history, get_best_model

# Impor setiap halaman sebagai modul
import pages.prediksi     as page_prediksi
import pages.evaluasi     as page_evaluasi
import pages.training     as page_training
import pages.perbandingan as page_perbandingan

#  Page config 
st.set_page_config(
    page_title="SDG Text Classifier",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

#  Inject CSS global ─
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

#  Load data (cached agar tidak reload setiap interaksi) ─
@st.cache_data
def get_data():
    results         = load_results()
    training_data   = load_training_history()
    best_model_name = get_best_model(results)
    return results, training_data, best_model_name

results, training_data, best_model_name = get_data()

#  Sidebar 
with st.sidebar:
    st.markdown("""
    <div style="padding:8px 0 20px;">
        <div style="font-size:22px;font-weight:700;color:#C9D1D9;letter-spacing:-0.5px;">
            🌱 SDG Classifier
        </div>
        <div style="font-size:11px;color:#4B5563;margin-top:4px;">
            NLP Tugas Besar · Universitas Muhammadiyah Malang
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    #  Navigasi ─
    PAGES = {
        "🔍 Prediksi Teks"     : "prediksi",
        "📊 Hasil Evaluasi"    : "evaluasi",
        "📈 Training History"  : "training",
        "⚖️ Perbandingan Model": "perbandingan",
    }
    selected_label = st.selectbox(
        "Navigasi",
        list(PAGES.keys()),
        label_visibility="collapsed",
    )
    current_page = PAGES[selected_label]

    st.markdown("---")

    #  Info dataset 
    st.markdown("""
    <div style="font-size:11px;color:#4B5563;text-transform:uppercase;
                letter-spacing:0.06em;font-weight:600;margin-bottom:10px;">
        Info Dataset
    </div>
    """, unsafe_allow_html=True)

    sidebar_info = [
        ("Dataset",       "OSDG Community Data"),
        ("Sumber",        "Zenodo 2024"),
        ("Total Sampel",  "~42.630 baris"),
        ("Filter",        f"Agreement ≥ {CONFIG['agreement_threshold']}"),
        ("Kelas Target",  "SDG 2 & SDG 15"),
        ("Split",         CONFIG["split"]),
        ("Max Length",    f"{CONFIG['max_length']} token"),
        ("Batch Size",    str(CONFIG["batch_size"])),
        ("Learning Rate", str(CONFIG["learning_rate"])),
        ("Epochs (maks)", str(CONFIG["epochs"])),
        ("Early Stopping",f"patience={CONFIG['patience']}"),
    ]
    for label, val in sidebar_info:
        st.markdown(f"""
        <div style="display:flex;justify-content:space-between;
                    padding:5px 0;border-bottom:1px solid #1A1A2E;">
            <span style="font-size:11px;color:#4B5563;">{label}</span>
            <span style="font-size:11px;color:#8892A0;text-align:right;">{val}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    #  Model terbaik ─
    best_r = results[best_model_name]
    st.markdown(f"""
    <div style="font-size:11px;color:#4B5563;text-transform:uppercase;
                letter-spacing:0.06em;font-weight:600;margin-bottom:8px;">
        Model Terbaik
    </div>
    <div style="background:#0A1F15;border:1px solid #065F46;border-radius:8px;padding:10px 12px;">
        <div style="font-size:13px;font-weight:600;color:#10B981;">{best_model_name}</div>
        <div style="font-size:11px;color:#4B5563;margin-top:4px;">
            F1-Macro
            <span style="color:#10B981;font-family:monospace;font-weight:600;">
                {best_r['f1_macro']:.4f}
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <div style="font-size:10px;color:#2D3748;line-height:1.6;">
        Tengku Rabbani Fitrah Jayakaton<br>
        Informatika · Semester 6
    </div>
    """, unsafe_allow_html=True)


#  Routing halaman 
if current_page == "prediksi":
    page_prediksi.render(results)

elif current_page == "evaluasi":
    page_evaluasi.render(results, best_model_name)

elif current_page == "training":
    page_training.render(training_data)

elif current_page == "perbandingan":
    page_perbandingan.render(results, best_model_name)