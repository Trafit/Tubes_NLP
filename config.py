
# config.py — Konstanta, hyperparameter, mock data, dan CSS global


#  Hyperparameter (sama dengan notebook) 
CONFIG = {
    "bert_model_name"      : "bert-base-uncased",
    "distilbert_model_name": "distilbert-base-uncased",
    "max_length"           : 128,
    "batch_size"           : 16,
    "epochs"               : 5,
    "learning_rate"        : 2e-5,
    "weight_decay"         : 0.01,
    "patience"             : 2,
    "agreement_threshold"  : 0.60,
    "target_sdgs"          : [2, 15],
    "seed"                 : 42,
    "split"                : "80 / 10 / 10",
}

#  Label mapping ─
LABEL_INFO = {
    "SDG 2" : {
        "desc" : "Zero Hunger — ketahanan pangan dan pertanian berkelanjutan",
        "color": "#10B981",
        "css"  : "sdg2",
        "bg"   : "#0A1F15",
        "border": "#065F46",
    },
    "SDG 15": {
        "desc" : "Life on Land — ekosistem darat dan keanekaragaman hayati",
        "color": "#3B82F6",
        "css"  : "sdg15",
        "bg"   : "#0A1628",
        "border": "#1E3A5F",
    },
}

#  Mock results — GANTI dengan nilai aktual dari notebook 
# Cara export dari Colab:
#   import json
#   results = {"Decision Tree + TF-IDF": {...}, "BERT": {...}, "DistilBERT": {...}}
#   with open("data/results.json","w") as f: json.dump(results, f, indent=2)
MOCK_RESULTS = {
    "Decision Tree + TF-IDF": {
        "accuracy"        : 0.8278,
        "f1_sdg2"         : 0.8200,
        "f1_sdg15"        : 0.8100,
        "f1_macro"        : 0.8150,
        "precision_sdg2"  : 0.8300,
        "recall_sdg2"     : 0.8100,
        "precision_sdg15" : 0.8000,
        "recall_sdg15"    : 0.8200,
        "cm"              : [[51, 5], [10, 72]],
        "color"           : "#F59E0B",
        "icon"            : "🌿",
    },
    "BERT": {
        "accuracy"        : 0.9021,
        "f1_sdg2"         : 0.9100,
        "f1_sdg15"        : 0.8950,
        "f1_macro"        : 0.9025,
        "precision_sdg2"  : 0.9200,
        "recall_sdg2"     : 0.9000,
        "precision_sdg15" : 0.8900,
        "recall_sdg15"    : 0.9000,
        "cm"              : [[54, 2], [6, 76]],
        "color"           : "#3B82F6",
        "icon"            : "⚡",
    },
    "DistilBERT": {
        "accuracy"        : 0.8892,
        "f1_sdg2"         : 0.8950,
        "f1_sdg15"        : 0.8820,
        "f1_macro"        : 0.8885,
        "precision_sdg2"  : 0.9000,
        "recall_sdg2"     : 0.8900,
        "precision_sdg15" : 0.8800,
        "recall_sdg15"    : 0.8840,
        "cm"              : [[53, 3], [8, 74]],
        "color"           : "#10B981",
        "icon"            : "🚀",
    },
}

MOCK_TRAINING = {
    "BERT": {
        "train_loss": [0.612, 0.398, 0.281, 0.198],
        "val_loss"  : [0.451, 0.352, 0.298, 0.287],
        "val_acc"   : [0.831, 0.872, 0.891, 0.896],
    },
    "DistilBERT": {
        "train_loss": [0.589, 0.381, 0.271, 0.201],
        "val_loss"  : [0.462, 0.368, 0.311, 0.304],
        "val_acc"   : [0.821, 0.858, 0.878, 0.882],
    },
}

#  Contoh teks untuk halaman prediksi ─
EXAMPLE_TEXTS = {
    "SDG 2 — Ketahanan Pangan": (
        "Implementing sustainable farming practices can significantly improve crop yields "
        "and food security in rural communities while reducing dependency on chemical fertilizers."
    ),
    "SDG 15 — Ekosistem Darat": (
        "Deforestation and land degradation continue to threaten biodiversity and terrestrial "
        "ecosystems, requiring urgent conservation and restoration efforts."
    ),
    "Ambigu (overlap)": (
        "Conservation of soil and water resources supports long-term agricultural sustainability "
        "and prevents land degradation in farming regions."
    ),
}

#  Keywords untuk simulasi prediksi ─
SDG2_KEYWORDS = [
    "hunger","food","agriculture","crop","farm","nutrition","harvest",
    "grain","livestock","rural","irrigation","seed","fertilizer",
    "food security","zero hunger","smallholder","arable","famine","malnutrition",
]
SDG15_KEYWORDS = [
    "biodiversity","deforestation","forest","ecosystem","land","wildlife",
    "habitat","species","terrestrial","desertification","degradation",
    "restoration","conservation","flora","fauna","wetland","sustainable land",
]

#  CSS global 
GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background-color: #0F1117; color: #E8EAF0; }

[data-testid="stSidebar"] {
    background-color: #161B27;
    border-right: 1px solid #1E2D3D;
}
[data-testid="stSidebar"] .stMarkdown p { color: #8892A0; font-size: 12px; }

.metric-card {
    background: linear-gradient(135deg, #161B27 0%, #1A2235 100%);
    border: 1px solid #1E2D3D;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 12px;
    position: relative;
    overflow: hidden;
}
.metric-card::before { content:''; position:absolute; top:0; left:0; right:0; height:2px; }
.metric-card.sdg2::before  { background: linear-gradient(90deg,#10B981,#059669); }
.metric-card.sdg15::before { background: linear-gradient(90deg,#3B82F6,#1D4ED8); }
.metric-card.macro::before { background: linear-gradient(90deg,#8B5CF6,#6D28D9); }
.metric-card.acc::before   { background: linear-gradient(90deg,#F59E0B,#D97706); }
.metric-label { font-size:11px; font-weight:600; letter-spacing:0.08em; text-transform:uppercase; color:#6B7A8D; margin-bottom:6px; }
.metric-value { font-size:32px; font-weight:700; font-family:'JetBrains Mono',monospace; line-height:1; }
.metric-value.green  { color:#10B981; }
.metric-value.blue   { color:#3B82F6; }
.metric-value.purple { color:#8B5CF6; }
.metric-value.amber  { color:#F59E0B; }
.metric-sub { font-size:12px; color:#4B5563; margin-top:4px; }

.section-header {
    display:flex; align-items:center; gap:10px;
    margin:28px 0 16px; padding-bottom:10px;
    border-bottom:1px solid #1E2D3D;
}
.section-title { font-size:16px; font-weight:600; color:#C9D1D9; margin:0; }
.section-badge {
    font-size:10px; font-weight:600; padding:2px 8px; border-radius:99px;
    background:#1E2D3D; color:#6B7A8D; letter-spacing:0.05em; text-transform:uppercase;
}

.pred-box { border-radius:12px; padding:20px 24px; margin:12px 0; border:1px solid; }
.pred-box.sdg2  { background:#0A1F15; border-color:#065F46; }
.pred-box.sdg15 { background:#0A1628; border-color:#1E3A5F; }
.pred-title { font-size:22px; font-weight:700; margin-bottom:4px; }
.pred-title.sdg2  { color:#10B981; }
.pred-title.sdg15 { color:#3B82F6; }
.pred-desc { font-size:13px; color:#6B7A8D; line-height:1.5; }
.conf-bar-wrap { margin-top:14px; background:#0D1117; border-radius:6px; height:8px; overflow:hidden; }
.conf-bar { height:100%; border-radius:6px; }
.conf-bar.sdg2  { background:linear-gradient(90deg,#059669,#10B981); }
.conf-bar.sdg15 { background:linear-gradient(90deg,#1D4ED8,#3B82F6); }

.stTabs [data-baseweb="tab-list"] { background-color:#161B27; border-radius:8px; padding:4px; gap:4px; }
.stTabs [data-baseweb="tab"] { border-radius:6px; color:#6B7A8D; font-size:13px; font-weight:500; }
.stTabs [aria-selected="true"] { background-color:#1E2D3D !important; color:#C9D1D9 !important; }

.stTextArea textarea {
    background-color:#161B27 !important; border:1px solid #1E2D3D !important;
    border-radius:8px !important; color:#C9D1D9 !important;
    font-family:'Inter',sans-serif !important; font-size:14px !important;
}
.stTextArea textarea:focus { border-color:#10B981 !important; box-shadow:0 0 0 2px rgba(16,185,129,0.15) !important; }

.stButton button {
    background:linear-gradient(135deg,#059669,#10B981) !important;
    color:white !important; border:none !important; border-radius:8px !important;
    font-weight:600 !important; font-size:14px !important;
    padding:10px 24px !important; width:100% !important;
}
.stButton button:hover { background:linear-gradient(135deg,#047857,#059669) !important; }

.stSelectbox > div > div { background-color:#161B27 !important; border-color:#1E2D3D !important; color:#C9D1D9 !important; }

.comparison-table { width:100%; border-collapse:collapse; font-size:13px; margin-top:8px; }
.comparison-table th {
    background:#161B27; color:#6B7A8D; font-size:10px; font-weight:600;
    letter-spacing:0.06em; text-transform:uppercase; padding:10px 14px;
    text-align:left; border-bottom:1px solid #1E2D3D;
}
.comparison-table td { padding:11px 14px; border-bottom:1px solid #0D1117; color:#C9D1D9; }
.comparison-table tr:hover td { background:#161B27; }
.best-row td { background:#0A1F15 !important; }
.best-row td:first-child { border-left:2px solid #10B981; padding-left:12px; }
.badge-best { font-size:10px; background:#065F46; color:#10B981; padding:2px 7px; border-radius:99px; font-weight:600; margin-left:6px; }
.mono { font-family:'JetBrains Mono',monospace; font-size:13px; }

.info-box { background:#0A1628; border:1px solid #1E3A5F; border-radius:10px; padding:14px 18px; font-size:13px; color:#93C5FD; margin:10px 0; line-height:1.6; }
.warn-box { background:#1A1200; border:1px solid #3D2E00; border-radius:10px; padding:14px 18px; font-size:13px; color:#FCD34D; margin:10px 0; line-height:1.6; }

hr { border-color:#1E2D3D !important; }
#MainMenu, footer, header { visibility:hidden; }
</style>
"""