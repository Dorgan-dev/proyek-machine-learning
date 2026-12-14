
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from datetime import datetime
from html import escape


# ================================================================
# 1. KONFIGURASI HALAMAN
# ================================================================

st.set_page_config(
    page_title="Deteksi Dini Stunting Balita",
    page_icon="🧒",
    layout="wide",
)


# ================================================================
# 2. CUSTOM CSS
# ================================================================

st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        color: #0F3460;
        text-align: center;
        margin-bottom: 0;
    }

    .sub-title {
        text-align: center;
        color: #546E7A;
        font-size: 1.05rem;
        margin-top: 4px;
    }

    .card {
        background: #ffffff;
        border-radius: 16px;
        padding: 22px 26px;
        box-shadow: 0 4px 14px rgba(15,52,96,0.08);
        border: 1px solid #E3F2FD;
    }

    .result-stunted {
        background: linear-gradient(135deg, #FFEBEE, #FFCDD2);
        border-left: 8px solid #C62828;
        border-radius: 14px;
        padding: 22px;
    }

    .result-normal {
        background: linear-gradient(135deg, #E8F5E9, #C8E6C9);
        border-left: 8px solid #2E7D32;
        border-radius: 14px;
        padding: 22px;
    }

    .big-label {
        font-size: 1.7rem;
        font-weight: 800;
        margin: 0;
    }

    .muted {
        color: #546E7A;
        font-size: 0.95rem;
    }

    .disclaimer {
        background: #FFF8E1;
        border-left: 6px solid #F9A825;
        padding: 12px 16px;
        border-radius: 10px;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)


# ================================================================
# 3. LOAD MODEL DAN SCALER
# ================================================================

@st.cache_resource
def load_artifacts():
    model = joblib.load("model_stunting_rf.joblib")
    scaler = joblib.load("scaler_stunting.joblib")

    return model, scaler


try:
    model, scaler = load_artifacts()
    artifacts_ok = True

except Exception as e:
    artifacts_ok = False
    load_error = str(e)


FEATURES = [
    "Gender",
    "Age (Month)",
    "Weight",
    "Height"
]


# ================================================================
# 4. FUNGSI PREPROCESSING DATA
# ================================================================

def preprocess_input(gender, age, weight, height):

    X_input = pd.DataFrame(
        [[
            gender,
            float(age),
            float(weight),
            float(height)
        ]],
        columns=FEATURES
    )

    # Fitur yang digunakan oleh scaler
    scale_cols = list(
        getattr(
            scaler,
            "feature_names_in_",
            ["Age (Month)", "Weight", "Height"]
        )
    )

    X_scaled = X_input.copy()

    # Scaling fitur numerik
    X_scaled[scale_cols] = scaler.transform(
        X_input[scale_cols]
    )

    # Menyesuaikan urutan fitur model
    if hasattr(model, "feature_names_in_"):
        X_scaled = X_scaled[
            list(model.feature_names_in_)
        ]

    return X_scaled


# ================================================================
# 5. FUNGSI PREDIKSI
# ================================================================

def predict_stunting(gender, age, weight, height):

    X_scaled = preprocess_input(
        gender,
        age,
        weight,
        height
    )

    pred = int(model.predict(X_scaled)[0])

    probabilities = model.predict_proba(X_scaled)[0]

    class_probabilities = dict(
        zip(model.classes_, probabilities)
    )

    prob_stunted = float(
        class_probabilities.get(1, 0)
    ) * 100

    prob_normal = float(
        class_probabilities.get(0, 0)
    ) * 100

    return pred, prob_stunted, prob_normal


# ================================================================
# 6. FUNGSI GAUGE CHART
# ================================================================

def create_gauge(prob_stunted, pred):

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_stunted,

            number={
                "suffix": "%"
            },

            title={
                "text": "Tingkat Risiko Stunting"
            },

            gauge={
                "axis": {
                    "range": [0, 100]
                },

                "bar": {
                    "color": "#C62828" if pred == 1 else "#2E7D32"
                },

                "steps": [
                    {
                        "range": [0, 40],
                        "color": "#E8F5E9"
                    },
                    {
                        "range": [40, 70],
                        "color": "#FFF8E1"
                    },
                    {
                        "range": [70, 100],
                        "color": "#FFEBEE"
                    }
                ],

                "threshold": {
                    "line": {
                        "color": "black",
                        "width": 3
                    },

                    "thickness": 0.8,
                    "value": 50
                }
            }
        )
    )

    fig.update_layout(
        height=300,
        margin=dict(
            l=20,
            r=20,
            t=50,
            b=10
        )
    )

    return fig


# ================================================================
# 7. HEADER
# ================================================================

st.markdown(
    '<p class="main-title">Deteksi Dini Stunting Balita</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-title">'
    'Sistem skrining awal berbasis Machine Learning '
    '(Random Forest)'
    '</p>',
    unsafe_allow_html=True
)

st.write("")


# ================================================================
# 8. VALIDASI MODEL
# ================================================================

if not artifacts_ok:
    st.error(f"Gagal memuat model/scaler: {load_error}")
    st.stop()


# ================================================================
# 9. INPUT DATA BALITA (SIDEBAR)
# ================================================================

with st.sidebar:

    st.header("Inputkan Data Balita")

    st.caption(
        "Isi data hasil pengukuran di Posyandu."
    )

    nama = st.text_input(
        "Nama balita (opsional)",
        placeholder="Contoh: Budi"
    )

    gender_label = st.radio(
        "Jenis kelamin",
        ["Laki-laki", "Perempuan"],
        horizontal=True
    )

    st.markdown("**Usia Balita**")

    col_thn, col_bln = st.columns(2)

    with col_thn:
        tahun = st.number_input(
            "Tahun",
            min_value=0,
            max_value=5,
            value=2,
            step=1
        )

    with col_bln:
        bulan = st.number_input(
            "Bulan",
            min_value=0,
            max_value=11,
            value=0,
            step=1
        )

    # Menghitung usia dalam bulan
    age = (tahun * 12) + bulan

    if age > 60:
        st.warning(
            "Maksimal usia yang didukung model adalah 60 bulan (5 tahun)."
        )

    st.caption(
        f"Total usia terhitung: **{age} bulan**"
    )

    height = st.number_input(
        "Tinggi badan (cm)",
        min_value=40.0,
        max_value=130.0,
        value=85.0,
        step=0.1
    )

    weight = st.number_input(
        "Berat badan (kg)",
        min_value=1.0,
        max_value=30.0,
        value=11.0,
        step=0.1
    )

    st.write("")

    predict_btn = st.button(
        "Periksa",
        width="stretch",
        type="primary",
        disabled=age > 60
    )


# ================================================================
# 10. ENCODING JENIS KELAMIN
# ================================================================

# Gender sesuai encoding saat training:
# F = 0, M = 1

gender_code = 1 if gender_label == "Laki-laki" else 0


# ================================================================
# 11. TAB UTAMA
# ================================================================

tab1, tab2, tab3 = st.tabs([
    "Hasil Analisis",
    "Cara Membaca Hasil",
    "Tentang Sistem"
])


# ================================================================
# TAB 1: HASIL ANALISIS
# ================================================================

with tab1:

    if not predict_btn:

        st.info(
            "Silakan isi data balita di sidebar kiri, "
            "lalu klik **Periksa**."
        )

    else:

        # Melakukan prediksi
        pred, prob_stunted, prob_normal = predict_stunting(
            gender_code,
            age,
            weight,
            height
        )

        nama_tampilan = escape(nama.strip() or "Balita")

        # Membagi tampilan hasil
        col_res, col_gauge = st.columns([1.1, 1])

        # --------------------------------------------------------
        # KARTU HASIL PREDIKSI
        # --------------------------------------------------------

        with col_res:

            if pred == 1:

                st.markdown(f"""
                <div class="result-stunted">

                    <p class="muted">
                        Hasil untuk <b>{nama_tampilan}</b>
                    </p>

                    <p class="big-label" style="color:#C62828;">
                        ⚠️ Terindikasi Stunting
                    </p>

                    <p class="muted">
                        Model memprediksi balita ini berisiko stunting.
                        Segera konsultasikan dengan tenaga kesehatan
                        di Posyandu atau Puskesmas terdekat.
                    </p>

                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown(f"""
                <div class="result-normal">

                    <p class="muted">
                        Hasil untuk <b>{nama_tampilan}</b>
                    </p>

                    <p class="big-label" style="color:#2E7D32;">
                        ✅ Tidak Terindikasi Stunting
                    </p>

                    <p class="muted">
                        Model memprediksi pertumbuhan balita ini
                        masih dalam kategori normal.
                        Tetap lakukan pemantauan rutin di Posyandu.
                    </p>

                </div>
                """, unsafe_allow_html=True)

            st.write("")

            # Menampilkan probabilitas
            m1, m2 = st.columns(2)

            m1.metric(
                "Probabilitas Stunting",
                f"{prob_stunted:.1f}%"
            )

            m2.metric(
                "Probabilitas Normal",
                f"{prob_normal:.1f}%"
            )

        # --------------------------------------------------------
        # GAUGE CHART
        # --------------------------------------------------------

        with col_gauge:

            fig = create_gauge(
                prob_stunted,
                pred
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        # --------------------------------------------------------
        # RINGKASAN DATA INPUT
        # --------------------------------------------------------

        st.markdown("#### Data yang Diinputkan")

        ringkasan = pd.DataFrame({
            "Komponen": [
                "Jenis Kelamin",
                "Usia",
                "Tinggi Badan",
                "Berat Badan"
            ],

            "Nilai": [
                str(gender_label),
                f"{age} bulan",
                f"{height:.1f} cm",
                f"{weight:.1f} kg"
            ]
        })

        st.dataframe(
            ringkasan,
            hide_index=True,
            width="stretch"
        )

        # --------------------------------------------------------
        # DISCLAIMER
        # --------------------------------------------------------

        waktu_pemeriksaan = datetime.now().strftime(
            "%d %B %Y, %H:%M"
        )

        st.markdown(
            f"""
            <div class="disclaimer">

                Hasil ini adalah <b>skrining awal</b>,
                bukan diagnosis medis.

                Pastikan pemeriksaan lanjutan dilakukan
                oleh dokter anak atau ahli gizi.

                <br><br>

                <b>Dicek pada:</b> {waktu_pemeriksaan}

            </div>
            """,
            unsafe_allow_html=True
        )


# ================================================================
# TAB 2: CARA MEMBACA HASIL
# ================================================================

with tab2:

    st.markdown("""
    ### Cara Membaca Hasil

    **⚠️ Terindikasi Stunting**

    Berarti model menilai kombinasi usia, tinggi, dan berat balita
    mirip dengan pola anak yang tergolong stunting pada data latih.

    **✅ Tidak Terindikasi Stunting**

    Berarti pola pertumbuhan balita dinilai normal oleh model.

    **Probabilitas**

    Menunjukkan probabilitas prediksi yang dihasilkan model.

    Misalnya, probabilitas stunting sebesar 85% menunjukkan
    keluaran probabilitas model sebesar 85%, bukan berarti
    85 dari 100 anak serupa pasti mengalami stunting.

    **Garis hitam di gauge (50%)**

    Menunjukkan batas keputusan visualisasi.
    """)

    st.markdown("""
    ### Tips Pengukuran yang Benar

    - Tinggi badan diukur dalam posisi berdiri (≥ 2 tahun)
      atau berbaring (< 2 tahun).
    - Berat badan ditimbang dengan timbangan yang sudah dikalibrasi,
      pakaian minimal.
    - Usia dihitung dalam bulan penuh sejak tanggal lahir.
    """)


# ================================================================
# TAB 3: TENTANG SISTEM
# ================================================================

with tab3:

    st.markdown("""
    ### Tentang Sistem

    Aplikasi ini adalah prototipe skrining awal stunting
    pada balita (0–59 bulan).

    - **Model:** Random Forest Classifier (100 pohon)
    - **Fitur:** Jenis kelamin, usia, berat badan, tinggi badan
    - **Dataset:** Stunting and Nutritional Status of Toddler,
      Jeneponto
    - **Sumber:** [Mendeley Data](https://data.mendeley.com/datasets/wzwpc9j5bx/4)

    **Performa pada Data Uji:**

    - Accuracy: 95,7%
    - Recall: 95,8%
    - ROC-AUC: 0,9926

    **Batasan:**

    Sistem ini tidak menggantikan diagnosis dokter,
    tidak memperhitungkan faktor genetik, sanitasi,
    atau riwayat asupan gizi, dan hanya berlaku
    untuk rentang usia 0–59 bulan.
    """)