# pages/prediksi.py — Halaman prediksi teks real-time
 

import time
import streamlit as st

from config import EXAMPLE_TEXTS, LABEL_INFO
from utils.preprocessing import clean_text, get_token_estimate, predict_text
from utils.plotting import plot_probability_bar
from utils.components import section_header, info_box


def render(results: dict):
    """
    Render halaman prediksi teks.

    Args:
        results: dict hasil evaluasi model (untuk menampilkan model yang tersedia)
    """
    st.markdown("""
    <div style="margin-bottom:24px;">
        <h1 style="font-size:26px;font-weight:700;color:#C9D1D9;margin:0 0 6px;">
            Klasifikasi Pernyataan SDG
        </h1>
        <p style="font-size:14px;color:#4B5563;margin:0;">
            Masukkan teks pernyataan keberlanjutan —
            model akan mengklasifikasikannya ke SDG 2 atau SDG 15.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Model selector ─────────────────────────────────────────────────────────
    selected_model = st.selectbox(
        "Pilih Model",
        list(results.keys()),
        index=1,  # default BERT
    )

    st.markdown("---")

    col_input, col_result = st.columns([1, 1], gap="large")

    # ── Input ──────────────────────────────────────────────────────────────────
    with col_input:
        st.markdown(
            section_header("Input Teks", "Bahasa Inggris"),
            unsafe_allow_html=True,
        )

        # Tombol contoh teks
        st.markdown(
            '<p style="font-size:11px;color:#4B5563;margin-bottom:6px;">Coba contoh teks:</p>',
            unsafe_allow_html=True,
        )
        ex_cols = st.columns(3)
        for i, (ex_label, ex_text) in enumerate(EXAMPLE_TEXTS.items()):
            short_label = ex_label.split("—")[0].strip()
            if ex_cols[i].button(short_label, key=f"ex_{i}"):
                st.session_state["input_text"] = ex_text

        input_text = st.text_area(
            "Teks",
            value=st.session_state.get("input_text", ""),
            height=160,
            placeholder="Ketik atau paste teks laporan keberlanjutan di sini...",
            label_visibility="collapsed",
        )

        # Info preprocessing
        if input_text.strip():
            word_count = len(clean_text(input_text).split())
            token_est  = get_token_estimate(input_text)
            st.markdown(
                info_box(
                    f"📝 <b>{word_count} kata</b> terdeteksi &nbsp;·&nbsp; "
                    f"~<b>{token_est} token</b> (maks 128) &nbsp;·&nbsp; "
                    f"Model: <b>{selected_model}</b>"
                ),
                unsafe_allow_html=True,
            )

        predict_btn = st.button(
            "🔍 Klasifikasikan Teks",
            disabled=not input_text.strip(),
        )

    # ── Output ─────────────────────────────────────────────────────────────────
    with col_result:
        st.markdown(
            section_header("Hasil Prediksi"),
            unsafe_allow_html=True,
        )

        if predict_btn and input_text.strip():
            with st.spinner("Memproses..."):
                time.sleep(0.6)
                pred = predict_text(input_text, selected_model)

            _render_prediction_result(pred, input_text)

        else:
            _render_empty_state()


def _render_prediction_result(pred: dict, original_text: str):
    """Render hasil prediksi beserta visualisasi probabilitas."""
    label      = pred["label"]
    prob_sdg2  = pred["prob_sdg2"]
    prob_sdg15 = pred["prob_sdg15"]
    confidence = max(prob_sdg2, prob_sdg15)
    info       = LABEL_INFO[label]

    st.markdown(f"""
    <div class="pred-box {info['css']}">
        <div class="pred-title {info['css']}">{label} ✓</div>
        <div class="pred-desc">{info['desc']}</div>
        <div style="margin-top:14px;">
            <div style="display:flex;justify-content:space-between;margin-bottom:5px;">
                <span style="font-size:11px;color:#4B5563;">Confidence</span>
                <span style="font-size:12px;font-weight:700;
                             color:{info['color']};font-family:monospace;">
                    {confidence:.1%}
                </span>
            </div>
            <div class="conf-bar-wrap">
                <div class="conf-bar {info['css']}"
                     style="width:{confidence*100:.1f}%"></div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Distribusi probabilitas
    st.markdown(
        '<p style="font-size:11px;color:#4B5563;text-transform:uppercase;'
        'letter-spacing:0.06em;font-weight:600;margin:16px 0 10px;">Distribusi Probabilitas</p>',
        unsafe_allow_html=True,
    )
    fig = plot_probability_bar(prob_sdg2, prob_sdg15)
    st.pyplot(fig, use_container_width=True)

    # Teks setelah preprocessing
    with st.expander("Lihat teks setelah preprocessing"):
        st.code(clean_text(original_text), language=None)


def _render_empty_state():
    """Placeholder saat belum ada input."""
    st.markdown("""
    <div style="height:280px;display:flex;flex-direction:column;align-items:center;
                justify-content:center;border:1px dashed #1E2D3D;border-radius:12px;
                color:#2D3748;text-align:center;gap:8px;">
        <div style="font-size:32px;">🌱</div>
        <div style="font-size:14px;font-weight:500;color:#4B5563;">
            Masukkan teks untuk diklasifikasikan
        </div>
        <div style="font-size:12px;color:#2D3748;">
            Klik contoh di atas atau ketik sendiri
        </div>
    </div>
    """, unsafe_allow_html=True)