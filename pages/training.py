# pages/training.py — Halaman training history (loss curve & epoch detail)


import numpy as np
import streamlit as st

from utils.plotting import plot_training_curves
from utils.components import section_header, warn_box
from config import CONFIG


def render(training_data: dict):
    """
    Render halaman training history.

    Args:
        training_data: dict history per model
                       {"BERT": {"train_loss":[], "val_loss":[], "val_acc":[]}, ...}
    """
    st.markdown("""
    <div style="margin-bottom:24px;">
        <h1 style="font-size:26px;font-weight:700;color:#C9D1D9;margin:0 0 6px;">
            Training History
        </h1>
        <p style="font-size:14px;color:#4B5563;margin:0;">
            Loss curve dan validation accuracy BERT & DistilBERT
            selama proses fine-tuning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        warn_box(
            "⚠️  Data di bawah adalah <b>hasil aktual dari notebook training kamu</b>. "
            "Ganti nilai <code>MOCK_TRAINING</code> di <code>config.py</code> atau "
            "export ke <code>data/training.json</code> dari Colab dengan "
            "<code>json.dump(bert_history, ...)</code>"
        ),
        unsafe_allow_html=True,
    )

    # ── Loss curve ────────────────────────────────────────────────────────────
    fig = plot_training_curves(training_data)
    st.pyplot(fig, use_container_width=True)

    # ── Epoch detail table ────────────────────────────────────────────────────
    st.markdown(
        section_header("Detail per Epoch"),
        unsafe_allow_html=True,
    )

    col_b, col_d = st.columns(2, gap="large")
    COLORS = {"BERT": "#3B82F6", "DistilBERT": "#10B981"}

    for col, (model_name, hist) in zip([col_b, col_d], training_data.items()):
        with col:
            color    = COLORS.get(model_name, "#8B5CF6")
            best_ep  = int(np.argmin(hist["val_loss"])) + 1

            st.markdown(
                f'<p style="font-size:13px;font-weight:600;color:{color};margin-bottom:8px;">'
                f'⚡ {model_name}</p>',
                unsafe_allow_html=True,
            )

            rows = ""
            for i, (tl, vl, va) in enumerate(
                zip(hist["train_loss"], hist["val_loss"], hist["val_acc"]), 1
            ):
                is_best_ep = (i == best_ep)
                row_style  = 'style="background:#0A1F15;"' if is_best_ep else ""
                badge      = '<span class="badge-best">best</span>' if is_best_ep else ""
                rows += f"""
                <tr {row_style}>
                    <td class="mono" style="color:#6B7A8D;">Epoch {i}{badge}</td>
                    <td class="mono" style="color:#F59E0B;">{tl:.4f}</td>
                    <td class="mono" style="color:{color};">{vl:.4f}</td>
                    <td class="mono" style="color:#10B981;">{va:.4f}</td>
                </tr>"""

            st.markdown(f"""
            <table class="comparison-table">
            <thead>
                <tr>
                    <th>Epoch</th>
                    <th>Train Loss</th>
                    <th>Val Loss</th>
                    <th>Val Acc</th>
                </tr>
            </thead>
            <tbody>{rows}</tbody>
            </table>
            """, unsafe_allow_html=True)

    # ── Panduan interpretasi ──────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        section_header("Cara Membaca Loss Curve"),
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    interpretations = [
        ("✅ Kondisi Ideal", "#10B981",
         "Train loss dan val loss sama-sama turun secara bertahap. "
         "Model belajar dengan baik tanpa overfitting."),
        ("⚠️ Overfitting", "#F59E0B",
         "Train loss terus turun tapi val loss mulai naik. "
         "Model hafal data training tapi gagal generalisasi ke data baru."),
        ("🛑 Early Stopping", "#3B82F6",
         f"Training dihentikan otomatis saat val loss tidak membaik selama "
         f"{CONFIG['patience']} epoch berturut-turut (patience={CONFIG['patience']})."),
    ]

    for col, (title, color, desc) in zip([c1, c2, c3], interpretations):
        with col:
            st.markdown(f"""
            <div style="background:#161B27;border:1px solid #1E2D3D;border-radius:10px;
                        padding:16px;border-top:2px solid {color};">
                <div style="font-size:13px;font-weight:600;color:{color};margin-bottom:8px;">
                    {title}
                </div>
                <div style="font-size:12px;color:#6B7A8D;line-height:1.6;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)