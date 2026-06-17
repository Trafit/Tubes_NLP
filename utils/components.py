# utils/components.py — Komponen HTML reusable untuk semua halaman

def metric_card(label: str, value: str, sub: str, css_class: str, value_class: str) -> str:
    """Kartu metrik dengan accent bar di atas."""
    return f"""
    <div class="metric-card {css_class}">
        <div class="metric-label">{label}</div>
        <div class="metric-value {value_class}">{value}</div>
        <div class="metric-sub">{sub}</div>
    </div>"""


def section_header(title: str, badge: str = "") -> str:
    """Header section dengan garis bawah dan opsional badge."""
    badge_html = f'<span class="section-badge">{badge}</span>' if badge else ""
    return f"""
    <div class="section-header">
        <span class="section-title">{title}</span>
        {badge_html}
    </div>"""


def info_box(content: str) -> str:
    return f'<div class="info-box">{content}</div>'


def warn_box(content: str) -> str:
    return f'<div class="warn-box">{content}</div>'


def classification_report_table(r: dict) -> str:
    """
    Tabel classification report dari dict hasil evaluasi model.

    Args:
        r: satu entry dari results dict (misal results["BERT"])
    """
    prec_macro = (r["precision_sdg2"] + r["precision_sdg15"]) / 2
    rec_macro  = (r["recall_sdg2"]    + r["recall_sdg15"])    / 2

    return f"""
    <table class="comparison-table">
    <thead>
        <tr><th>Kelas</th><th>Precision</th><th>Recall</th><th>F1-Score</th></tr>
    </thead>
    <tbody>
        <tr>
            <td>
                <span style="color:#10B981;font-weight:600;">SDG 2</span>
                <span style="font-size:10px;color:#4B5563;"> Zero Hunger</span>
            </td>
            <td class="mono">{r['precision_sdg2']:.4f}</td>
            <td class="mono">{r['recall_sdg2']:.4f}</td>
            <td class="mono" style="color:#10B981;font-weight:600;">{r['f1_sdg2']:.4f}</td>
        </tr>
        <tr>
            <td>
                <span style="color:#3B82F6;font-weight:600;">SDG 15</span>
                <span style="font-size:10px;color:#4B5563;"> Life on Land</span>
            </td>
            <td class="mono">{r['precision_sdg15']:.4f}</td>
            <td class="mono">{r['recall_sdg15']:.4f}</td>
            <td class="mono" style="color:#3B82F6;font-weight:600;">{r['f1_sdg15']:.4f}</td>
        </tr>
        <tr style="background:#0D1117;">
            <td style="color:#6B7A8D;font-size:12px;">Macro Avg</td>
            <td class="mono" style="color:#8B5CF6;">{prec_macro:.4f}</td>
            <td class="mono" style="color:#8B5CF6;">{rec_macro:.4f}</td>
            <td class="mono" style="color:#8B5CF6;font-weight:600;">{r['f1_macro']:.4f}</td>
        </tr>
    </tbody>
    </table>"""


def accuracy_bar(accuracy: float) -> str:
    """Progress bar untuk accuracy keseluruhan."""
    return f"""
    <div style="margin-top:16px;">
        <p style="font-size:11px;color:#4B5563;text-transform:uppercase;
                  letter-spacing:0.06em;font-weight:600;">Accuracy Keseluruhan</p>
        <div style="display:flex;align-items:center;gap:12px;margin-top:6px;">
            <div style="flex:1;background:#0D1117;border-radius:6px;height:8px;overflow:hidden;">
                <div style="width:{accuracy*100:.1f}%;height:100%;
                            background:linear-gradient(90deg,#D97706,#F59E0B);
                            border-radius:6px;"></div>
            </div>
            <span style="font-family:monospace;color:#F59E0B;font-weight:700;font-size:15px;">
                {accuracy:.4f}
            </span>
        </div>
    </div>"""


def comparison_table_full(results: dict, best_model_name: str) -> str:
    """Tabel perbandingan lengkap semua model."""
    rows = ""
    for model_name, r in results.items():
        is_best    = model_name == best_model_name
        row_class  = "best-row" if is_best else ""
        badge      = '<span class="badge-best">TERBAIK</span>' if is_best else ""
        rows += f"""
        <tr class="{row_class}">
            <td><span style="font-weight:600;color:#C9D1D9;">{r['icon']} {model_name}</span>{badge}</td>
            <td class="mono" style="color:#F59E0B;">{r['accuracy']:.4f}</td>
            <td class="mono" style="color:#10B981;">{r['f1_sdg2']:.4f}</td>
            <td class="mono">{r['precision_sdg2']:.4f}</td>
            <td class="mono">{r['recall_sdg2']:.4f}</td>
            <td class="mono" style="color:#3B82F6;">{r['f1_sdg15']:.4f}</td>
            <td class="mono">{r['precision_sdg15']:.4f}</td>
            <td class="mono">{r['recall_sdg15']:.4f}</td>
            <td class="mono" style="color:#8B5CF6;font-weight:700;">{r['f1_macro']:.4f}</td>
        </tr>"""

    return f"""
    <table class="comparison-table">
    <thead>
        <tr>
            <th>Model</th>
            <th>Accuracy</th>
            <th>F1 SDG2</th><th>Prec SDG2</th><th>Rec SDG2</th>
            <th>F1 SDG15</th><th>Prec SDG15</th><th>Rec SDG15</th>
            <th>F1 Macro</th>
        </tr>
    </thead>
    <tbody>{rows}</tbody>
    </table>"""