import io
from pathlib import Path

import joblib
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import butter, sosfiltfilt, lfilter

BASE_DIR = Path(__file__).resolve().parent
# Nama standar untuk deployment. Nama file hasil upload juga didukung sebagai fallback.
MODEL_CANDIDATES = [
    BASE_DIR / "model_tangisan_bayi.joblib",
    BASE_DIR / "model_tangisan_bayi (7).joblib",
]
MODEL_PATH = next((p for p in MODEL_CANDIDATES if p.exists()), MODEL_CANDIDATES[0])

SR = 8000
N_MFCC = 13
HOP = 256
UKURAN_FRAME = 512
JARAK_FRAME = 256
AMBANG_YAKIN = 0.50

KELAS_ID = {
    "hungry": "Lapar",
    "tired": "Lelah",
    "discomfort": "Tidak nyaman",
    "belly_pain": "Sakit perut",
    "burping": "Perlu sendawa",
}
LABEL_ORDER = ["belly_pain", "burping", "discomfort", "hungry", "tired"]
LABEL_ID = [KELAS_ID[x] for x in LABEL_ORDER]

JUMLAH_KELAS = {
    "Sakit perut": 16,
    "Perlu sendawa": 8,
    "Tidak nyaman": 27,
    "Lapar": 382,
    "Lelah": 24,
}
FILTER_HIGHPASS = butter(4, 150, btype="highpass", fs=SR, output="sos")

st.set_page_config(
    page_title="Klasifikasi Suara Tangisan Bayi",
    page_icon="👶",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# DESAIN DASHBOARD (TIDAK MEMERLUKAN FILE GAMBAR)
# ==========================================

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #F5F9FF 0%, #EAF3FF 55%, #F8FBFF 100%);
        color: #203B5B;
    }
    [data-testid="stSidebar"] {
        background: #E8F1FC;
        border-right: 1px solid #D7E5F5;
    }
    h1, h2, h3 {
        color: #183B63;
        letter-spacing: -0.4px;
    }
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #DCE8F5;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 3px 12px rgba(34, 75, 120, 0.05);
    }
    [data-testid="stMetricLabel"] {
        color: #607A98;
    }
    [data-testid="stMetricValue"] {
        color: #1D4D7A;
    }
    div[data-testid="stTabs"] button {
        color: #315A82;
        font-weight: 600;
    }
    .visual-placeholder {
        min-height: 190px;
        padding: 28px 22px;
        border: 1px dashed #AFC8E2;
        border-radius: 16px;
        background: rgba(255,255,255,0.78);
        text-align: center;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        margin: 8px 0 18px 0;
    }
    .visual-placeholder-icon {
        font-size: 32px;
        margin-bottom: 8px;
    }
    .visual-placeholder-title {
        color: #244F78;
        font-size: 17px;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .visual-placeholder-text {
        color: #71869D;
        font-size: 13px;
        max-width: 560px;
        line-height: 1.55;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #DCE8F5;
        border-radius: 12px;
        overflow: hidden;
    }
    .stAlert {
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

def bersihkan_audio(audio):
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size < 64:
        raise ValueError("Audio terlalu pendek untuk diproses. Gunakan rekaman minimal 0,5 detik.")
    if not np.isfinite(audio).all():
        raise ValueError("Audio mengandung nilai yang tidak valid.")
    audio = sosfiltfilt(FILTER_HIGHPASS, audio)
    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    audio = lfilter([1, -0.97], [1], audio)
    return audio.astype(np.float32)

def deteksi_audio_aktif(audio, ambang=0.15):
    energi_frame = librosa.feature.rms(
        y=audio,
        frame_length=UKURAN_FRAME,
        hop_length=JARAK_FRAME
    )[0]
    maksimum = float(energi_frame.max()) if energi_frame.size else 0.0
    if maksimum <= 1e-10:
        return np.ones(energi_frame.shape, dtype=bool)
    frame_aktif = energi_frame > ambang * maksimum
    if frame_aktif.sum() < 5:
        frame_aktif[:] = True
    return frame_aktif

def ekstrak_fitur(audio_mentah):
    # Samakan preprocessing dan 44 fitur dengan notebook.
    audio = bersihkan_audio(audio_mentah)
    aktif = deteksi_audio_aktif(audio)

    mfcc = librosa.feature.mfcc(
        y=audio, sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=HOP
    )
    delta = librosa.feature.delta(
        mfcc, width=3 if mfcc.shape[1] < 9 else 9
    )
    centroid = librosa.feature.spectral_centroid(
        y=audio, sr=SR, n_fft=512, hop_length=HOP
    )
    zcr = librosa.feature.zero_crossing_rate(
        audio, frame_length=512, hop_length=HOP
    )
    rms = librosa.feature.rms(
        y=audio, frame_length=512, hop_length=HOP
    )

    mask = aktif[:mfcc.shape[1]]
    mfcc, delta, centroid, zcr, rms = [
        feature[:, mask] for feature in (mfcc, delta, centroid, zcr, rms)
    ]
    if mfcc.shape[1] == 0:
        raise ValueError("Tidak ditemukan bagian audio aktif. Coba rekaman yang lebih jelas.")
    fitur = np.r_[
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
        delta.std(axis=1),
        centroid.mean(),
        centroid.std(),
        zcr.mean(),
        rms.mean(),
        rms.std(),
    ]
    if fitur.size != 44:
        raise ValueError(f"Jumlah fitur tidak sesuai: diperoleh {fitur.size}, seharusnya 44.")
    if not np.isfinite(fitur).all():
        raise ValueError("Ekstraksi fitur menghasilkan nilai tidak valid.")
    return fitur

@st.cache_resource
def muat_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "File model tidak ditemukan. Letakkan model_tangisan_bayi.joblib "
            "satu folder dengan app_tangisan_bayi_revisi.py."
        )
    bundle = joblib.load(MODEL_PATH)
    # Notebook menyimpan {"model": model_final}; tetap dukung model langsung.
    model = bundle["model"] if isinstance(bundle, dict) and "model" in bundle else bundle
    jumlah_fitur = getattr(model, "n_features_in_", None)
    if jumlah_fitur is not None and jumlah_fitur != 44:
        raise ValueError(
            f"Model mengharapkan {jumlah_fitur} fitur, sedangkan aplikasi menghasilkan 44."
        )
    if not hasattr(model, "classes_"):
        raise ValueError("File model tidak memiliki atribut classes_. Periksa file .joblib.")
    return model

def prediksi_suara(audio, model):
    features = ekstrak_fitur(audio).reshape(1, -1)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
    else:
        # Notebook menggunakan softmax dari decision_function sebagai skor perkiraan.
        scores = np.asarray(model.decision_function(features)).ravel()
        scores = scores - scores.max()
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum()

    names = [KELAS_ID.get(label, str(label)) for label in model.classes_]
    table = pd.Series(probabilities, index=names).sort_values(ascending=False)
    prediction = table.index[0] if table.iloc[0] >= AMBANG_YAKIN else "Tidak yakin"
    return prediction, table

def tampilkan_gambar(filename, caption=None):
    """
    Menampilkan gambar jika file tersedia.
    Jika tidak tersedia, tampilkan panel informatif yang dibuat langsung
    oleh Streamlit. Dashboard tetap bisa dijalankan tanpa folder aset.
    """
    path = BASE_DIR / filename

    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        judul = caption or filename.replace("_", " ").replace(".png", "").title()
        st.markdown(
            f"""
            <div class="visual-placeholder">
                <div class="visual-placeholder-icon">📊</div>
                <div class="visual-placeholder-title">{judul}</div>
                <div class="visual-placeholder-text">
                    Visualisasi ini belum disertakan sebagai file gambar.
                    Dashboard tetap berjalan; ringkasan angka dan tabel terkait
                    tetap dapat dilihat pada bagian ini.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

def plot_peluang(table):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    shown = table.iloc[::-1]
    ax.barh(shown.index, shown.values)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Skor hasil softmax dari decision function")
    ax.set_title("Skor relatif setiap kategori")
    ax.grid(axis="x", alpha=0.25)
    for i, value in enumerate(shown.values):
        ax.text(min(value + 0.01, 0.97), i, f"{value:.1%}", va="center")
    fig.tight_layout()
    return fig

def plot_audio(audio):
    cleaned = bersihkan_audio(audio)
    active = deteksi_audio_aktif(cleaned)
    times = np.arange(len(audio)) / SR
    frame_times = librosa.frames_to_time(
        np.arange(len(active)), sr=SR, hop_length=JARAK_FRAME
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    axes[0].plot(times, audio, linewidth=0.6)
    axes[0].set_title("Audio asli")
    axes[1].plot(np.arange(len(cleaned)) / SR, cleaned, linewidth=0.6)
    axes[1].fill_between(
        frame_times, -1, 1, where=active, alpha=0.2, label="Frame aktif"
    )
    axes[1].set_title("Setelah preprocessing")
    for ax in axes:
        ax.set_xlabel("Waktu (detik)")
        ax.set_ylabel("Amplitudo")
        ax.grid(alpha=0.2)
    axes[1].legend()
    fig.tight_layout()
    return fig

st.title("👶 Dashboard Klasifikasi Suara Tangisan Bayi")
st.caption(
    "Donate-a-Cry Corpus | Eksplorasi data | Preprocessing | MFCC | DTW | "
    "Evaluasi model | Prediksi audio"
)

with st.sidebar:
    st.header("Tentang dashboard")
    st.write("Dashboard ini menampilkan kembali visualisasi dan hasil eksperimen notebook ADS (6). File gambar eksternal bersifat opsional.")
    st.divider()
    st.subheader("Dataset")
    st.metric("Jumlah rekaman", "457")
    st.metric("Kategori tangisan", "5")
    st.metric("Sample rate", "8.000 Hz")
    st.metric("Fitur model", "44")
    st.caption("Model terpilih pada notebook: SVM RBF + undersampling.")
    st.warning(
        "Aplikasi ini merupakan demonstrasi machine learning, bukan alat diagnosis "
        "atau pengganti pemeriksaan tenaga kesehatan."
    )

tabs = st.tabs([
    "📌 Ringkasan",
    "📊 Eksplorasi data",
    "🎛️ Preprocessing",
    "🎼 MFCC & DTW",
    "🧪 Evaluasi model",
    "🎙️ Prediksi suara",
])

with tabs[0]:
    st.subheader("Ringkasan analisis")
    a, b, c, d = st.columns(4)
    a.metric("Rekaman", "457")
    b.metric("Kelas", "5")
    c.metric("Rata-rata audio aktif", "41,19%")
    d.metric("Rata-rata rasio DTW", "1,001")
    st.markdown("#### Distribusi kelas")
    tampilkan_gambar("01_distribusi_kelas.png")
    st.markdown("#### Alur analisis")
    st.markdown(
        "1. Eksplorasi 457 rekaman Donate-a-Cry Corpus.\n"
        "2. Preprocessing: high-pass filter 150 Hz, normalisasi, pre-emphasis 0,97, "
        "dan deteksi frame aktif.\n"
        "3. Ekstraksi MFCC dan analisis jarak menggunakan DTW.\n"
        "4. Membandingkan SVM linear, SVM RBF, SVM poly, dan Random Forest "
        "dengan beberapa strategi penanganan ketidakseimbangan.\n"
        "5. Evaluasi pada data test dan prediksi audio baru."
    )
    st.info(
        "Kelas Lapar berjumlah 382 rekaman (83,6%), sehingga dataset sangat tidak "
        "seimbang. Balanced accuracy dan F1 macro perlu diperhatikan selain accuracy."
    )

with tabs[1]:
    st.subheader("Eksplorasi dataset")
    st.write("Dataset terdiri dari 457 rekaman dengan lima kategori tangisan.")
    col1, col2 = st.columns(2)
    with col1:
        tampilkan_gambar("01_distribusi_kelas.png", "Jumlah rekaman per kelas")
    with col2:
        tampilkan_gambar("02_gender_umur.png", "Distribusi jenis kelamin dan umur")
    st.markdown("#### Rincian jumlah rekaman")
    distribution = pd.DataFrame({
        "Kategori": ["Lapar", "Tidak nyaman", "Lelah", "Sakit perut", "Perlu sendawa"],
        "Label": ["hungry", "discomfort", "tired", "belly_pain", "burping"],
        "Jumlah": [382, 27, 24, 16, 8],
        "Persentase (%)": [83.6, 5.9, 5.3, 3.5, 1.8],
    })
    st.dataframe(distribution, hide_index=True, use_container_width=True)
    st.markdown("#### Rekaman per kelas dan umur bayi")
    age_table = pd.DataFrame({
        "Kategori": ["Lapar", "Lelah", "Perlu sendawa", "Sakit perut", "Tidak nyaman"],
        "0–4 minggu": [133, 6, 1, 3, 6],
        "4–8 minggu": [42, 3, 2, 1, 7],
        "2–6 bulan": [130, 13, 4, 4, 11],
        "7–24 bulan": [68, 2, 1, 8, 2],
        "2–11 tahun": [9, 0, 0, 0, 1],
    })
    st.dataframe(age_table, hide_index=True, use_container_width=True)
    st.markdown("#### Contoh gelombang audio dan spektrogram")
    tampilkan_gambar("03_waveform_spektrogram.png")

with tabs[2]:
    st.subheader("Preprocessing audio")
    st.markdown(
        "Berdasarkan notebook, preprocessing mencakup high-pass filter 150 Hz, "
        "normalisasi amplitudo, pre-emphasis 0,97, dan deteksi frame aktif dengan "
        "ambang 15% dari RMS maksimum."
    )
    tampilkan_gambar("04_preprocessing_audio.png")
    st.markdown("#### Ringkasan proporsi audio aktif (457 rekaman)")
    summary = pd.DataFrame({
        "Statistik": ["Jumlah", "Rata-rata", "Standar deviasi", "Minimum", "Kuartil 1", "Median", "Kuartil 3", "Maksimum"],
        "Audio aktif (%)": [457, 41.19, 21.07, 2.74, 24.42, 40.28, 57.41, 100.00],
        "Jeda atau hening (%)": [457, 58.81, 21.07, 0.00, 42.59, 59.72, 75.58, 97.26],
    })
    st.dataframe(summary, hide_index=True, use_container_width=True)
    st.markdown("#### Rata-rata audio aktif per kelas")
    st.dataframe(pd.DataFrame({
        "Label": ["belly_pain", "burping", "discomfort", "hungry", "tired"],
        "Kategori": ["Sakit perut", "Perlu sendawa", "Tidak nyaman", "Lapar", "Lelah"],
        "Audio aktif (%)": [44.52, 51.31, 45.65, 40.55, 40.67],
    }), hide_index=True, use_container_width=True)

with tabs[3]:
    st.subheader("Ekstraksi MFCC")
    st.write(
        "Notebook menggunakan 13 koefisien MFCC, HOP 256, dan CMVN pada sekuens "
        "MFCC untuk analisis DTW. Contoh sekuens berukuran 67 frame × 13 koefisien; "
        "panjang sekuens bervariasi dari 6 hingga 219 frame."
    )
    tampilkan_gambar("05_mfcc_cmvn.png")
    st.divider()
    st.subheader("Analisis jarak Dynamic Time Warping (DTW)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Pasangan rekaman", "104.196")
    c2.metric("Rata-rata jarak", "46,2")
    c3.metric("Median jarak", "47,1")
    st.markdown("#### Rata-rata jarak DTW antar kelas")
    tampilkan_gambar("06_heatmap_dtw_antarkelas.png")
    st.markdown("#### Matriks jarak DTW seluruh rekaman")
    tampilkan_gambar("07_matriks_dtw.png")
    st.markdown("#### Rasio jarak dalam kelas terhadap antar kelas")
    tampilkan_gambar("08_rasio_dtw.png")
    st.warning(
        "Rata-rata rasio DTW adalah 1,001. Nilai yang mendekati 1 menunjukkan "
        "jarak dalam kelas dan jarak antar kelas relatif serupa, sehingga pola "
        "antar kategori belum terpisah dengan jelas."
    )

with tabs[4]:
    st.subheader("Perbandingan model dan evaluasi")
    st.write(
        "Pembagian data menggunakan StratifiedGroupKFold: 338 rekaman train dan "
        "119 rekaman test. Jumlah grup perangkat adalah 221."
    )
    st.markdown("#### Perbandingan model pada cross-validation data train")
    tampilkan_gambar("09_perbandingan_model_cv.png")
    cv_table = pd.DataFrame([
        ["SVM linear", "tanpa penanganan", .772, .288, .283],
        ["SVM linear", "SMOTE", .663, .266, .256],
        ["SVM poly", "SMOTE", .725, .264, .245],
        ["SVM linear", "class_weight", .601, .251, .228],
        ["SVM rbf", "class_weight", .704, .198, .217],
        ["SVM poly", "class_weight", .805, .222, .212],
        ["SVM rbf", "undersampling + SMOTE", .559, .219, .211],
        ["Random Forest", "undersampling + SMOTE", .450, .278, .204],
        ["Random Forest", "undersampling", .574, .220, .201],
        ["Random Forest", "class_weight", .849, .200, .184],
        ["Random Forest", "tanpa penanganan", .849, .200, .184],
        ["SVM rbf", "tanpa penanganan", .849, .200, .184],
        ["SVM poly", "tanpa penanganan", .840, .198, .183],
        ["Random Forest", "SMOTE", .840, .198, .183],
        ["SVM rbf", "SMOTE", .822, .194, .181],
        ["SVM poly", "undersampling + SMOTE", .361, .271, .174],
        ["SVM poly", "undersampling", .447, .221, .171],
        ["SVM rbf", "undersampling", .441, .199, .168],
        ["SVM linear", "undersampling + SMOTE", .308, .243, .155],
        ["SVM linear", "undersampling", .308, .225, .146],
    ], columns=["Model", "Strategi", "Accuracy", "Balanced accuracy", "F1 macro"])
    st.dataframe(cv_table, hide_index=True, use_container_width=True)
    st.markdown("#### Hasil data test")
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", "34,5%")
    m2.metric("Balanced accuracy", "15,5%")
    m3.metric("F1 macro", "15,1%")
    st.write("Konfigurasi terpilih pada notebook: **SVM RBF + undersampling**.")
    tampilkan_gambar("10_confusion_matrix_test.png")
    report = pd.DataFrame({
        "Kategori": ["Sakit perut", "Perlu sendawa", "Tidak nyaman", "Lapar", "Lelah"],
        "Precision": [0.00, 0.00, 0.00, 0.83, 0.15],
        "Recall": [0.00, 0.00, 0.00, 0.40, 0.38],
        "F1-score": [0.00, 0.00, 0.00, 0.54, 0.21],
        "Support": [5, 2, 9, 95, 8],
    })
    st.markdown("#### Classification report")
    st.dataframe(report, hide_index=True, use_container_width=True)
    st.markdown("#### PCA 2D")
    tampilkan_gambar("11_pca_svm.png")
    st.error(
        "Interpretasi notebook: model belum berhasil mengenali kelas Sakit perut, "
        "Perlu sendawa, dan Tidak nyaman pada data test. Accuracy 34,5% perlu dibaca "
        "bersama balanced accuracy 15,5% dan F1 macro 15,1%."
    )

with tabs[5]:
    st.subheader("Prediksi suara baru")
    st.write(
        "Unggah rekaman WAV untuk mendapatkan prediksi kategori dan skor relatif "
        "masing-masing kelas. Proses fitur mengikuti preprocessing dan ekstraksi "
        "44 fitur pada notebook."
    )
    if not MODEL_PATH.exists():
        st.error(
            "File model belum ditemukan. Pastikan `model_tangisan_bayi.joblib` "
            "berada satu folder dengan file aplikasi Streamlit."
        )
    else:
        try:
            model = muat_model()
            st.success("Model berhasil dimuat.")
            uploaded = st.file_uploader("Pilih audio tangisan bayi (.wav)", type=["wav"])
            if uploaded is not None:
                st.audio(uploaded.getvalue(), format="audio/wav")
                try:
                    data_audio = uploaded.getvalue()
                    if not data_audio:
                        raise ValueError("File audio kosong.")
                    audio, _ = librosa.load(io.BytesIO(data_audio), sr=SR, mono=True)
                    if len(audio) < SR * 0.5:
                        raise ValueError("Durasi audio kurang dari 0,5 detik. Unggah rekaman yang lebih panjang.")
                    if np.max(np.abs(audio)) < 1e-5:
                        raise ValueError("Audio terlalu senyap atau kosong. Gunakan rekaman dengan suara yang terdengar.")
                    with st.spinner("Memproses audio dan menghitung prediksi..."):
                        prediction, table = prediksi_suara(audio, model)
                    st.markdown("#### Hasil prediksi")
                    if prediction == "Tidak yakin":
                        st.warning(
                            f"Skor tertinggi: **{table.index[0]}** ({table.iloc[0]:.1%}). "
                            f"Nilai di bawah ambang {AMBANG_YAKIN:.0%}, sehingga ditampilkan sebagai tidak yakin."
                        )
                    else:
                        st.success(f"Prediksi model: **{prediction}**")
                    st.pyplot(plot_peluang(table), use_container_width=True)
                    st.dataframe(
                        table.rename("Skor relatif").to_frame().style.format("{:.1%}"),
                        use_container_width=True
                    )
                    with st.expander("Lihat gelombang audio dan preprocessing"):
                        st.pyplot(plot_audio(audio), use_container_width=True)
                except Exception as error:
                    st.error(f"Audio tidak dapat diproses: {error}")
        except Exception as error:
            st.error(
                "Model gagal dimuat. Pastikan versi library pada requirements.txt "
                f"sesuai dan file model tidak rusak. Detail: {error}"
            )
    st.caption(
        "Skor softmax dari SVM decision function merupakan skor perkiraan, bukan "
        "probabilitas terkalibrasi atau diagnosis medis."
    )

st.divider()
st.caption(
    "Dashboard ini menampilkan output visualisasi dan hasil eksperimen dari notebook ADS (6). "
    "Angka evaluasi merupakan hasil yang tercatat pada notebook; prediksi audio baru dihitung "
    "ketika file WAV diunggah."
)
