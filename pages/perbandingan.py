# pages/perbandingan.py — Halaman perbandingan akhir semua model


import streamlit as st

from utils.plotting import plot_f1_comparison
from utils.components import section_header, comparison_table_full


def render(results: dict, best_model_name: str):
    """
    Render halaman perbandingan semua model.

    Args:
        results         : dict hasil evaluasi semua model
        best_model_name : nama model dengan F1-Macro tertinggi
    """
    st.markdown("""
    <div style="margin-bottom:24px;">
        <h1 style="font-size:26px;font-weight:700;color:#C9D1D9;margin:0 0 6px;">
            Perbandingan Semua Model
        </h1>
        <p style="font-size:14px;color:#4B5563;margin:0;">
            Hasil akhir Decision Tree + TF-IDF vs BERT vs DistilBERT
            pada test set yang identik.
        </p>
    </div>
    """, unsafe_allow_html=True)

    best_r       = results[best_model_name]
    baseline_f1  = results["Decision Tree + TF-IDF"]["f1_macro"]
    improvement  = best_r["f1_macro"] - baseline_f1

    # ── Best model highlight ──────────────────────────────────────────────────
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#0A1F15,#0D1117);
                border:1px solid #065F46; border-radius:12px;
                padding:20px 24px; margin-bottom:20px;
                display:flex; justify-content:space-between; align-items:center;">
        <div>
            <div style="font-size:12px;color:#059669;font-weight:600;
                        text-transform:uppercase;letter-spacing:0.06em;margin-bottom:6px;">
                🏆 Model Terbaik
            </div>
            <div style="font-size:22px;font-weight:700;color:#10B981;">
                {best_model_name}
            </div>
            <div style="font-size:13px;color:#4B5563;margin-top:4px;">
                F1-Macro
                <span style="color:#10B981;font-family:monospace;font-weight:700;">
                    {best_r['f1_macro']:.4f}
                </span>
                &nbsp;·&nbsp; Accuracy
                <span style="color:#F59E0B;font-family:monospace;font-weight:700;">
                    {best_r['accuracy']:.4f}
                </span>
            </div>
        </div>
        <div style="text-align:right;">
            <div style="font-size:12px;color:#4B5563;margin-bottom:4px;">
                Peningkatan vs Baseline
            </div>
            <div style="font-size:28px;font-weight:700;color:#10B981;font-family:monospace;">
                +{improvement:.4f}
            </div>
            <div style="font-size:12px;color:#059669;">
                ({improvement * 100:.2f}% lebih tinggi)
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Bar chart F1 ──────────────────────────────────────────────────────────
    fig = plot_f1_comparison(results)
    st.pyplot(fig, use_container_width=True)

    # ── Tabel lengkap ─────────────────────────────────────────────────────────
    st.markdown(
        section_header("Tabel Ringkasan Lengkap"),
        unsafe_allow_html=True,
    )
    st.markdown(
        comparison_table_full(results, best_model_name),
        unsafe_allow_html=True,
    )

    # ── Analisis otomatis ─────────────────────────────────────────────────────
    st.markdown(
        section_header("Analisis Otomatis", "Siap dibaca saat presentasi"),
        unsafe_allow_html=True,
    )

    bert_f1   = results["BERT"]["f1_macro"]
    distil_f1 = results["DistilBERT"]["f1_macro"]
    gap_bd    = bert_f1 - distil_f1

    st.markdown(f"""
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
        <div class="info-box">
            <b>Baseline vs BERT</b><br>
            TF-IDF + Decision Tree menghasilkan F1-Macro <b>{baseline_f1:.4f}</b>.
            Setelah fine-tuning BERT, performa naik menjadi <b>{bert_f1:.4f}</b>
            — peningkatan sebesar <b>+{(bert_f1 - baseline_f1):.4f}</b>.
            Ini membuktikan bahwa pemahaman konteks kalimat secara bidirectional
            memberikan keunggulan nyata untuk teks domain keberlanjutan.
        </div>
        <div class="info-box">
            <b>BERT vs DistilBERT</b><br>
            DistilBERT hanya selisih <b>{gap_bd:.4f}</b> F1-Macro di bawah BERT,
            namun dengan ukuran model <b>40% lebih kecil</b> dan training lebih cepat.
            Untuk skenario deployment dengan resource terbatas,
            DistilBERT adalah trade-off yang sangat kompetitif.
        </div>
    </div>
    """, unsafe_allow_html=True)