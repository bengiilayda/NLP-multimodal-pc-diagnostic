import os
import tempfile
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from telemetry_collector import SystemTelemetryCollector
from nlp_extractor import UserComplaintNLPExtractor
from vision_analyzer import ScreenshotVisionAnalyzer, create_sample_bsod_image
from fusion_engine import MultimodalEvidenceFusionEngine

# Sayfa Yapılandırması
st.set_page_config(
    page_title="NEXUS-AI | Multimodal PC Diagnostic Command Center",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# 1. HAREKETLİ SİNİR AĞI ARKA PLANI + GLASSMORPHISM MÜHENDİSLİK TASARIMI
# ==============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

    /* Ana arka planı şeffaf yap ki arkadaki hareketli canvas görünsün */
    .stApp {
        background: radial-gradient(circle at 20% 20%, rgba(15, 23, 42, 0.88) 0%, rgba(2, 6, 23, 0.96) 100%) !important;
        font-family: 'Inter', sans-serif;
        color: #e2e8f0;
    }

    /* Yan Panel (Sidebar) Glassmorphism */
    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.72) !important;
        backdrop-filter: blur(16px) !important;
        border-right: 1px solid rgba(56, 189, 248, 0.25);
    }

    /* Üst Başlık Efekti */
    .cyber-title {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.5px;
        margin-bottom: 0.1rem;
    }

    .cyber-subtitle {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.88rem;
        color: #94a3b8;
        margin-bottom: 1.2rem;
    }

    /* Canlı Durum Rozeti (Pulse Animasyonu) */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.45);
        color: #34d399;
        padding: 4px 12px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        margin-bottom: 12px;
    }
    .pulse-dot {
        width: 8px;
        height: 8px;
        background-color: #10b981;
        border-radius: 50%;
        box-shadow: 0 0 8px #10b981;
        animation: pulseAnim 1.5s infinite;
    }
    @keyframes pulseAnim {
        0% { transform: scale(0.95); opacity: 0.7; }
        50% { transform: scale(1.25); opacity: 1; }
        100% { transform: scale(0.95); opacity: 0.7; }
    }

    /* Cam Teşhis Kutusu */
    .glass-diagnosis {
        background: rgba(15, 23, 42, 0.65);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(56, 189, 248, 0.45);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45), inset 0 0 20px rgba(56, 189, 248, 0.08);
        padding: 22px;
        border-radius: 14px;
        margin-bottom: 18px;
    }

    /* Kanıt Kartları */
    .evidence-card {
        background: rgba(30, 41, 59, 0.58);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-left: 4px solid #38bdf8;
        padding: 14px 18px;
        border-radius: 10px;
        margin-bottom: 10px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .evidence-card:hover {
        transform: translateX(4px);
        border-left-color: #f472b6;
    }

    /* Çözüm Adımı Kutuları */
    .solution-step {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(129, 140, 248, 0.25);
        padding: 10px 14px;
        border-radius: 8px;
        margin-bottom: 8px;
        font-size: 0.92rem;
    }

    /* Buton Parlama Efekti */
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0284c7, #4f46e5) !important;
        border: 1px solid rgba(56, 189, 248, 0.5) !important;
        box-shadow: 0 0 18px rgba(56, 189, 248, 0.35) !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 700 !important;
        transition: all 0.25s ease !important;
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 0 28px rgba(129, 140, 248, 0.65) !important;
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# Arka Plan Hareketli Sinir Ağı (HTML5 Canvas Enjeksiyonu)
components.html("""
<script>
const parentDoc = window.parent.document;
if (!parentDoc.getElementById('neural-bg-canvas')) {
    const canvas = parentDoc.createElement('canvas');
    canvas.id = 'neural-bg-canvas';
    canvas.style.position = 'fixed';
    canvas.style.top = '0';
    canvas.style.left = '0';
    canvas.style.width = '100vw';
    canvas.style.height = '100vh';
    canvas.style.zIndex = '0';
    canvas.style.pointerEvents = 'none';
    parentDoc.body.appendChild(canvas);

    const ctx = canvas.getContext('2d');
    let width = canvas.width = window.parent.innerWidth;
    let height = canvas.height = window.parent.innerHeight;

    window.parent.addEventListener('resize', () => {
        width = canvas.width = window.parent.innerWidth;
        height = canvas.height = window.parent.innerHeight;
    });

    const nodes = [];
    const nodeCount = 65;
    for (let i = 0; i < nodeCount; i++) {
        nodes.push({
            x: Math.random() * width,
            y: Math.random() * height,
            vx: (Math.random() - 0.5) * 0.65,
            vy: (Math.random() - 0.5) * 0.65,
            radius: Math.random() * 2 + 1.2
        });
    }

    function animate() {
        ctx.clearRect(0, 0, width, height);
        for (let i = 0; i < nodeCount; i++) {
            let n1 = nodes[i];
            n1.x += n1.vx;
            n1.y += n1.vy;

            if (n1.x < 0 || n1.x > width) n1.vx *= -1;
            if (n1.y < 0 || n1.y > height) n1.vy *= -1;

            ctx.beginPath();
            ctx.arc(n1.x, n1.y, n1.radius, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(56, 189, 248, 0.55)';
            ctx.fill();

            for (let j = i + 1; j < nodeCount; j++) {
                let n2 = nodes[j];
                let dx = n1.x - n2.x;
                let dy = n1.y - n2.y;
                let dist = Math.sqrt(dx * dx + dy * dy);
                if (dist < 145) {
                    ctx.beginPath();
                    ctx.moveTo(n1.x, n1.y);
                    ctx.lineTo(n2.x, n2.y);
                    ctx.strokeStyle = `rgba(129, 140, 248, ${(1 - dist / 145) * 0.28})`;
                    ctx.lineWidth = 1;
                    ctx.stroke();
                }
            }
        }
        requestAnimationFrame(animate);
    }
    animate();
}
</script>
""", height=0, width=0)

# Modülleri Önbelleğe Al
@st.cache_resource
def load_engines():
    return (
        SystemTelemetryCollector(max_events=12),
        UserComplaintNLPExtractor(),
        ScreenshotVisionAnalyzer(),
        MultimodalEvidenceFusionEngine()
    )

collector, nlp_engine, vision_engine, fusion_engine = load_engines()

# Yardımcı: Mini Radar Kadranı (Gauge)
def make_mini_gauge(value: float, title: str, color: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={'suffix': "%", 'font': {'size': 18, 'color': '#f8fafc', 'family': 'JetBrains Mono'}},
        title={'text': title, 'font': {'size': 12, 'color': '#94a3b8'}},
        gauge={
            'axis': {'range': [0, 100], 'visible': False},
            'bar': {'color': color},
            'bgcolor': "rgba(30, 41, 59, 0.6)",
            'borderwidth': 0
        }
    ))
    fig.update_layout(
        height=115,
        margin=dict(l=8, r=8, t=28, b=5),
        paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig

# ==============================================================================
# ÜST BAŞLIK VE DURUM ROZETİ
# ==============================================================================
st.markdown("""
<div class="status-badge">
    <span class="pulse-dot"></span>
    <span>NEURAL FUSION ENGINE v2.4 // TELEMETRY & VISION STREAM ACTIVE</span>
</div>
<div class="cyber-title">⚡ MULTIMODAL AI PC DIAGNOSTIC ENGINE</div>
<div class="cyber-subtitle">[ NLP Semantic Extraction ] + [ Windows Kernel Telemetry ] + [ OCR/VLM Evidence Fusion ]</div>
""", unsafe_allow_html=True)

# ==============================================================================
# YAN PANEL: CANLI SİSTEM TELEMETRİSİ VE RADAR KADRANLARI
# ==============================================================================
with st.sidebar:
    st.markdown("### 🛰️ CANLI DONANIM TELEMETRİSİ")
    if st.button("🔄 Sensörleri Yenile", use_container_width=True):
        st.cache_data.clear()

    telemetry = collector.collect_all()
    hw = telemetry.get("hardware_metrics", {})

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(make_mini_gauge(hw.get('cpu_usage_percent', 0), "CPU YÜKÜ", "#38bdf8"), use_container_width=True)
    with g2:
        st.plotly_chart(make_mini_gauge(hw.get('ram_usage_percent', 0), "RAM YÜKÜ", "#818cf8"), use_container_width=True)

    st.plotly_chart(make_mini_gauge(hw.get('disk_usage_percent', 0), f"DISK C: ({hw.get('disk_free_gb', 0)} GB Boş)", "#f472b6"), use_container_width=True)
    st.caption(f"🖥️ OS: `{hw.get('os', 'Windows')}`")

    st.divider()
    st.markdown("### 📡 WINDOWS EVENT LOG AKIŞI")
    logs = telemetry.get("recent_event_logs", [])
    if logs and "event_id" in logs[0]:
        for lg in logs[:5]:
            badge = "🔴" if lg["level"] == "ERROR" else "🟠"
            st.markdown(f"{badge} **`ID:{lg['event_id']}`** · `{lg['source']}`")
            st.caption(lg["message_snippet"][:80] + "...")
    else:
        st.info("Kritik hata logu bulunamadı.")

# ==============================================================================
# ANA SEKMELER
# ==============================================================================
tab_diag, tab_eval = st.tabs(["🧠 CANLI HATA TEŞHİS KOKPİTİ", "📊 DENEYSEL KARŞILAŞTIRMA (ABLATION STUDY)"])

with tab_diag:
    col_input, col_output = st.columns([1, 1.25], gap="large")

    with col_input:
        st.markdown("#### 01 // MULTIMODAL GİRDİ TERMİNALİ")

        preset = st.selectbox(
            "⚡ Hızlı Simülasyon Senaryosu:",
            [
                "Serbest Giriş (Kendi Problemimi Yazacağım)",
                "Senaryo A: Oyun Oynarken Mavi Ekran ve GPU Çökmesi",
                "Senaryo B: Chrome'da Sayfalar Açılmıyor / DNS Zaman Aşımı",
                "Senaryo C: Bilgisayar Çok Yavaşladı ve Yanıt Vermiyor"
            ]
        )

        default_text = ""
        use_sample_bsod = False
        if "Senaryo A" in preset:
            default_text = "Oyun oynarken ekran aniden dondu, fanlar çok hızlı dönmeye başladı ve mavi ekran verip yeniden başladı."
            use_sample_bsod = True
        elif "Senaryo B" in preset:
            default_text = "Dünden beri Google Chrome'da sayfalar yüklenmiyor, internet bağlı görünüyor ama sitelere girmiyor."
        elif "Senaryo C" in preset:
            default_text = "Bilgisayarım son günlerde aşırı yavaşladı, uygulamalar yanıt vermiyor ve bellek dolmuş gibi kasıyor."

        user_complaint = st.text_area(
            "Doğal Dil Şikayet Girdisi:",
            value=default_text,
            height=115,
            placeholder="Yaşadığınız teknik sorunu detaylıca yazın..."
        )

        uploaded_file = st.file_uploader(
            "Görsel Kanıt Yükle (Hata Penceresi / BSOD - PNG/JPG):",
            type=["png", "jpg", "jpeg"]
        )

        if use_sample_bsod and uploaded_file is None:
            st.info("💡 Senaryo A için otomatik örnek BSOD (Mavi Ekran) görseli yüklendi.")

        use_live_telemetry = st.checkbox("Kernel Event Log ve donanım metriklerini kanıt havuzuna bağla", value=True)

        diagnosis_mode = st.radio(
            "Füzyon Mimari Modu:",
            ["multimodal", "nlp_system", "nlp_only"],
            format_func=lambda x: {
                "multimodal": "🚀 Tam Multimodal (NLP + Sistem Telemetrisi + Görsel OCR)",
                "nlp_system": "⚙️ Hibrit (NLP + Sistem Verileri)",
                "nlp_only": "📝 Baseline (Yalnızca NLP Metin Analizi)"
            }[x]
        )

        analyze_btn = st.button("⚡ KANITLARI BİRLEŞTİR VE TEŞHİS ET", type="primary", use_container_width=True)

    with col_output:
        st.markdown("#### 02 // AÇIKLANABİLİR TEŞHİS VE KANIT HARİTASI")

        if analyze_btn:
            if not user_complaint.strip():
                st.warning("Lütfen önce yaşadığınız problemi metin kutusuna yazın.")
            else:
                with st.spinner("Çoklu modaliteler işleniyor, kanıt grafiği oluşturuluyor..."):
                    nlp_res = nlp_engine.analyze_complaint(user_complaint)
                    sys_res = telemetry if use_live_telemetry else None

                    vision_res = None
                    img_to_show = None
                    if uploaded_file is not None:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                            tmp.write(uploaded_file.read())
                            tmp_path = tmp.name
                        annotated_out = os.path.join(tempfile.gettempdir(), "annotated_out.png")
                        vision_res = vision_engine.analyze_image(tmp_path, annotated_out)
                        if os.path.exists(annotated_out):
                            img_to_show = annotated_out
                    elif use_sample_bsod:
                        sample_path = os.path.join(tempfile.gettempdir(), "demo_bsod.png")
                        annotated_out = os.path.join(tempfile.gettempdir(), "demo_bsod_annotated.png")
                        create_sample_bsod_image(sample_path)
                        vision_res = vision_engine.analyze_image(sample_path, annotated_out)
                        if os.path.exists(annotated_out):
                            img_to_show = annotated_out

                    final_report = fusion_engine.diagnose(
                        nlp_data=nlp_res,
                        telemetry_data=sys_res,
                        vision_data=vision_res,
                        mode=diagnosis_mode
                    )

                # Cam Teşhis Kartı
                st.markdown(f"""
                <div class="glass-diagnosis">
                    <div style="font-family:'JetBrains Mono',monospace; color:#38bdf8; font-size:0.82rem;">
                        [ KÖK NEDEN TEŞHİSİ // {final_report['category'].upper()} ]
                    </div>
                    <div style="color:#ffffff; font-size:1.45rem; font-weight:700; margin:8px 0;">
                        {final_report['primary_diagnosis']}
                    </div>
                    <div style="font-family:'JetBrains Mono',monospace; color:#34d399; font-size:1.05rem; font-weight:700;">
                        GÜVEN SKORU: %{final_report['confidence_percent']}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Modalite Katkı Grafiği
                contrib = final_report["modality_contributions"]
                fig_contrib = go.Figure(go.Bar(
                    x=list(contrib.values()),
                    y=list(contrib.keys()),
                    orientation='h',
                    marker=dict(
                        color=['#38bdf8', '#818cf8', '#f472b6'],
                        line=dict(color='rgba(255,255,255,0.3)', width=1)
                    ),
                    text=[f"%{v}" for v in contrib.values()],
                    textposition='auto'
                ))
                fig_contrib.update_layout(
                    title="Modalite Bazlı Kanıt Ağırlık Dağılımı (%)",
                    height=205,
                    margin=dict(l=10, r=10, t=35, b=10),
                    xaxis=dict(range=[0, 100], gridcolor='rgba(148,163,184,0.12)'),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e2e8f0", family="JetBrains Mono")
                )
                st.plotly_chart(fig_contrib, use_container_width=True)

                # OCR İşaretli Görsel
                if img_to_show and vision_res:
                    with st.expander("🖼️ Görsel Kanıt İşaretlemesi (OCR Bounding Box)", expanded=True):
                        st.image(img_to_show, caption=f"Bağlam: {vision_res.get('visual_context')}", use_container_width=True)
                        if vision_res.get("detected_error_codes"):
                            st.success(f"Yakalanan Hata Kodları: {', '.join(vision_res['detected_error_codes'])}")

                # Kanıt Kartları
                st.markdown("##### 🔎 Dayanak Kanıt Zinciri (XAI Traceability)")
                evidences = final_report.get("supporting_evidences", [])
                if evidences:
                    for ev in evidences:
                        st.markdown(f"""
                        <div class="evidence-card">
                            <div style="font-family:'JetBrains Mono',monospace; color:#38bdf8; font-size:0.85rem; font-weight:700;">
                                ▸ {ev['source']}
                            </div>
                            <div style="font-size:0.9rem; color:#e2e8f0; margin:4px 0;">{ev['detail']}</div>
                            <div style="font-family:'JetBrains Mono',monospace; font-size:0.78rem; color:#f472b6;">
                                Sinyaller: {', '.join(ev['matched_signals'])}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("Seçili modda eşleşen spesifik kanıt sinyali bulunamadı.")

                # Çözüm Adımları
                st.markdown("##### 🛠️ Mühendislik Çözüm Protokolü")
                for idx, step in enumerate(final_report["recommended_solutions"], 1):
                    st.markdown(f"""
                    <div class="solution-step">
                        <strong style="color:#818cf8;">[ADIM 0{idx}]</strong> {step}
                    </div>
                    """, unsafe_allow_html=True)

                with st.expander("🧬 NLP Yapılandırılmış JSON Çıktısı"):
                    st.json(nlp_res)
        else:
            st.info("👈 Sol terminalden bir senaryo seçin veya probleminizi girip **'KANITLARI BİRLEŞTİR VE TEŞHİS ET'** butonuna basın.")

# ==============================================================================
# SEKME 2: DENEYSEL KARŞILAŞTIRMA (ABLATION STUDY - 60 SENARYO CANLI CSV)
# ==============================================================================
with tab_eval:
    st.markdown("#### 📈 MİMARİ ABLATION ÇALIŞMASI (60 GERÇEKÇİ SENARYO)")
    st.caption("5 hata kategorisi x 12 senaryo (Kolay, Orta ve Belirsiz/Zor) üzerinde gerçekleştirilen deneysel kıyaslama.")

    if os.path.exists("experiment_results.csv"):
        eval_df = pd.read_csv("experiment_results.csv")
    else:
        st.warning("Henüz deney çalıştırılmamış. Lütfen terminalde `python benchmark_eval.py` çalıştırın.")
        eval_df = pd.DataFrame()

    if not eval_df.empty:
        c1, c2 = st.columns(2)
        with c1:
            fig_acc = px.bar(
                eval_df,
                x="Model Yaklaşımı",
                y=["Top-1 Doğruluk (%)", "Top-3 Doğruluk (%)"],
                barmode="group",
                title="Genel Teşhis Doğruluğu (Top-1 vs Top-3)",
                color_discrete_sequence=["#38bdf8", "#818cf8"]
            )
            fig_acc.update_layout(yaxis=dict(range=[0, 105]), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"))
            st.plotly_chart(fig_acc, use_container_width=True)

        with c2:
            if os.path.exists("difficulty_breakdown.csv"):
                diff_df = pd.read_csv("difficulty_breakdown.csv")
                fig_diff = px.bar(
                    diff_df,
                    x="Model Yaklaşımı",
                    y=["Kolay Senaryo Doğruluğu (%)", "Orta Senaryo Doğruluğu (%)", "Zor (Belirsiz) Senaryo Doğruluğu (%)"],
                    barmode="group",
                    title="Zorluk Seviyesine Göre Doğruluk Kırılımı (%)",
                    color_discrete_sequence=["#34d399", "#fbbf24", "#f472b6"]
                )
                fig_diff.update_layout(yaxis=dict(range=[0, 105]), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"))
                st.plotly_chart(fig_diff, use_container_width=True)
            else:
                fig_faith = px.bar(
                    eval_df,
                    x="Model Yaklaşımı",
                    y=["Ortalama Güven (%)"],
                    title="Ortalama Teşhis Güven Skoru (%)",
                    color_discrete_sequence=["#34d399"]
                )
                fig_faith.update_layout(yaxis=dict(range=[0, 105]), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0"))
                st.plotly_chart(fig_faith, use_container_width=True)

        st.markdown("#### 📋 1. Genel Ablation Ölçüm Tablosu")
        st.dataframe(eval_df, use_container_width=True, hide_index=True)

        if os.path.exists("difficulty_breakdown.csv"):
            st.markdown("#### 📋 2. Zorluk Seviyesi Kırılım Tablosu")
            st.dataframe(diff_df, use_container_width=True, hide_index=True) 