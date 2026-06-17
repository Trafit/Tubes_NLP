# pages/evaluasi.py — Halaman hasil evaluasi model per tab

import streamlit as st

from utils.plotting import plot_confusion_matrix
from utils.components import (
    metric_card,
    section_header,
    info_box,
    classification_report_table,
    accuracy_bar,
)


def render(results: dict, best_model_name: str):
    """
    Render halaman evaluasi dengan tab per model.

    Args:
        results         : dict hasil evaluasi semua model
        best_model_name : nama model dengan F1-Macro tertinggi
    """
    st.markdown("""
    <div style="margin-bottom:24px;">
        <h1 style="font-size:26px;font-weight:700;color:#C9D1D9;margin:0 0 6px;">
            Hasil Evaluasi Model
        </h1>
        <p style="font-size:14px;color:#4B5563;margin:0;">
            Performa setiap model pada test set — 10% data yang tidak pernah
            dilihat model selama training maupun validasi.
        </p>
    </div>
    """, unsafe_allow_html=True)

    tab_labels = [f"{results[m]['icon']} {m}" for m in results]
    tabs       = st.tabs(tab_labels)

    for tab, model_name in zip(tabs, results.keys()):
        with tab:
            _render_model_tab(
                model_name=model_name,
                r=results[model_name],
                is_best=(model_name == best_model_name),
            )


def _render_model_tab(model_name: str, r: dict, is_best: bool):
    """Render konten satu tab model."""

    # ── Badge model terbaik ───────────────────────────────────────────────────
    if is_best:
        st.markdown(
            info_box(
                f"🏆 <b>{model_name}</b> adalah model terbaik berdasarkan F1-Macro "
                f"dengan nilai <b>{r['f1_macro']:.4f}</b>"
            ),
            unsafe_allow_html=True,
        )

    # ── Metric cards ──────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Accuracy",   f"{r['accuracy']:.4f}", "Test set",    "acc",   "amber"),
        (c2, "F1 — SDG 2", f"{r['f1_sdg2']:.4f}",  "Zero Hunger", "sdg2",  "green"),
        (c3, "F1 — SDG 15",f"{r['f1_sdg15']:.4f}", "Life on Land","sdg15", "blue"),
        (c4, "F1 — Macro", f"{r['f1_macro']:.4f}", "Rata-rata",   "macro", "purple"),
    ]
    for col, label, value, sub, css, val_class in cards:
        with col:
            st.markdown(
                metric_card(label, value, sub, css, val_class),
                unsafe_allow_html=True,
            )

    # ── Classification report + confusion matrix ───────────────────────────────
    col_rep, col_cm = st.columns([1, 1], gap="large")

    with col_rep:
        st.markdown(
            section_header("Classification Report"),
            unsafe_allow_html=True,
        )
        st.markdown(
            classification_report_table(r),
            unsafe_allow_html=True,
        )
        st.markdown(
            accuracy_bar(r["accuracy"]),
            unsafe_allow_html=True,
        )

    with col_cm:
        st.markdown(
            section_header("Confusion Matrix"),
            unsafe_allow_html=True,
        )
        fig = plot_confusion_matrix(r["cm"], model_name, r["color"])
        st.pyplot(fig, use_container_width=True)
        st.markdown(
            '<div style="font-size:11px;color:#2D3748;text-align:center;margin-top:4px;">'
            'Diagonal utama = prediksi benar · Di luar diagonal = kesalahan klasifikasi'
            '</div>',
            unsafe_allow_html=True,
        )