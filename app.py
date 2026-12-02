import os

# Harus diatur sebelum TensorFlow diimpor.
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# ---------------------------------------------------------------------
# Konfigurasi aplikasi dan lokasi model
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_FILE = "emosi_vggface.h5"
CONFIG_FILE = "model_config.json"

AKURASI_UJI = "71.37%"  # Sesuaikan jika hasil evaluasi final berubah.

LABEL_ID = {
    "angry": "Marah",
    "disgust": "Jijik",
    "fear": "Takut",
    "happy": "Senang",
    "neutral": "Netral",
    "sad": "Sedih",
    "surprise": "Terkejut",
}


def baca_secret(nama, default=None):
    """
    Membaca konfigurasi dari environment variable atau Streamlit Secrets.
    HF_TOKEN bersifat opsional untuk repository Hugging Face yang public.
    """
    nilai = os.environ.get(nama)
    if nilai:
        return nilai

    try:
        nilai = st.secrets.get(nama, default)
    except Exception:
        nilai = default

    return nilai or default


# ---------------------------------------------------------------------
# Mengambil model: lokal terlebih dahulu, kemudian Hugging Face Hub
# ---------------------------------------------------------------------
def cari_file_model():
    """
    Urutan pencarian:
    1. Gunakan model lokal di model/ jika tersedia.
    2. Jika tidak ada, unduh model dari Hugging Face Hub.

    Di Streamlit Community Cloud, file .h5 tidak disimpan di GitHub.
    Karena itu, aplikasi akan mengambilnya dari Hugging Face.
    """
    model_lokal = MODEL_DIR / MODEL_FILE

    if model_lokal.is_file():
        return str(model_lokal)

    repo_id = baca_secret("HF_REPO")
    token = baca_secret("HF_TOKEN")
    revision = baca_secret("HF_REVISION", "main")
    nama_file = baca_secret("HF_FILENAME", MODEL_FILE)

    if not repo_id:
        raise RuntimeError(
            "Model lokal tidak ditemukan dan HF_REPO belum diatur. "
            "Tambahkan HF_REPO pada Streamlit Secrets dengan format "
            "'username/nama-repository'."
        )

    from huggingface_hub import hf_hub_download

    try:
        lokasi_model = hf_hub_download(
            repo_id=repo_id,
            filename=nama_file,
            repo_type="model",
            revision=revision,
            token=token if token else None,
        )
    except Exception as exc:
        raise RuntimeError(
            "Gagal mengunduh model dari Hugging Face Hub. Periksa HF_REPO, "
            "nama file model, akses repository, dan HF_TOKEN jika repository private."
        ) from exc

    return lokasi_model


# Cache model agar tidak diunduh dan dimuat ulang setiap Streamlit melakukan rerun.
@st.cache_resource(show_spinner="Mengunduh dan memuat model VGG-Face...")
def muat_model():
    config_path = MODEL_DIR / CONFIG_FILE

    if not config_path.is_file():
        raise FileNotFoundError(
            f"File konfigurasi `{CONFIG_FILE}` tidak ditemukan di folder `model/`. "
            "Pastikan file ini ikut diunggah ke GitHub."
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    # Validasi sederhana agar kesalahan konfigurasi mudah diketahui.
    kunci_wajib = ["class_names", "img_size", "mean_rgb"]
    kunci_hilang = [kunci for kunci in kunci_wajib if kunci not in config]
    if kunci_hilang:
        raise ValueError(
            "Isi model_config.json belum lengkap. Kunci yang tidak ditemukan: "
            + ", ".join(kunci_hilang)
        )

    path_model = cari_file_model()

    try:
        model = tf.keras.models.load_model(path_model, compile=False)
    except Exception as exc:
        raise RuntimeError(
            "File model berhasil ditemukan, tetapi gagal dimuat oleh TensorFlow. "
            "Pastikan versi TensorFlow/tf-keras sesuai dengan lingkungan training "
            "dan file H5 tidak rusak."
        ) from exc

    return model, config


@st.cache_resource
def muat_detektor_wajah():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )


# ---------------------------------------------------------------------
# Preprocessing gambar
# ---------------------------------------------------------------------
def buka_gambar(file_gambar):
    """Membaca gambar, memperbaiki orientasi EXIF, lalu mengubahnya ke BGR."""
    img = ImageOps.exif_transpose(Image.open(file_gambar)).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    sisi_terpanjang = max(img_bgr.shape[:2])
    if sisi_terpanjang > 1024:
        skala = 1024 / sisi_terpanjang
        img_bgr = cv2.resize(img_bgr, None, fx=skala, fy=skala)

    return img_bgr


def siapkan_wajah(img_bgr, ukuran):
    """
    Deteksi wajah, potong wajah terbesar, lalu sesuaikan dengan input model.
    FER2013 menggunakan grayscale 48x48, sedangkan VGG-Face menerima 224x224x3.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    wajah = muat_detektor_wajah().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )

    ditemukan = len(wajah) > 0
    if ditemukan:
        x, y, w, h = max(wajah, key=lambda f: f[2] * f[3])
        gray = gray[y:y + h, x:x + w]

    gray = cv2.resize(gray, (48, 48))
    gray = cv2.resize(gray, (ukuran, ukuran))
    wajah_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    return wajah_rgb, ditemukan


def prediksi(model, wajah_rgb, mean):
    x = wajah_rgb.astype("float32")[None, ...] - mean
    return model(x, training=False).numpy()[0]


# ---------------------------------------------------------------------
# Explainable AI: LIME
# ---------------------------------------------------------------------
def jelaskan_lime(model, wajah_rgb, mean, label, jumlah_sampel):
    from lime import lime_image
    from skimage.segmentation import mark_boundaries, slic

    def fungsi_prediksi(gambar):
        x = np.asarray(gambar, dtype="float32") - mean
        return model.predict(x, batch_size=16, verbose=0)

    explainer = lime_image.LimeImageExplainer()
    hasil = explainer.explain_instance(
        wajah_rgb.astype("double"),
        fungsi_prediksi,
        labels=(int(label),),
        hide_color=0,
        num_samples=jumlah_sampel,
        batch_size=16,
        segmentation_fn=lambda gambar: slic(
            gambar, n_segments=40, compactness=10, start_label=1
        ),
    )

    gambar, mask = hasil.get_image_and_mask(
        label,
        positive_only=False,
        num_features=8,
        hide_rest=False,
    )
    return mark_boundaries(gambar / 255.0, mask)


# ---------------------------------------------------------------------
# Menampilkan hasil prediksi
# ---------------------------------------------------------------------
def tampilkan_hasil(img_bgr, model, config, pakai_lime, jumlah_sampel):
    kelas = config["class_names"]
    mean = np.asarray(config["mean_rgb"], dtype="float32")

    wajah, ditemukan = siapkan_wajah(img_bgr, int(config["img_size"]))
    probabilitas = prediksi(model, wajah, mean)
    indeks = int(probabilitas.argmax())

    if not ditemukan:
        st.warning(
            "Wajah tidak terdeteksi. Seluruh gambar akan dianalisis, "
            "sehingga hasil prediksi mungkin kurang akurat."
        )

    kiri, kanan = st.columns([1, 1.4], gap="large")

    with kiri:
        st.image(wajah, caption="Wajah yang dianalisis", width="stretch")

    with kanan:
        st.caption("Perkiraan emosi")
        st.header(LABEL_ID.get(kelas[indeks], kelas[indeks]))
        st.caption(f"Keyakinan model {probabilitas[indeks] * 100:.1f}%")

        tabel = pd.DataFrame(
            {
                "Emosi": [LABEL_ID.get(k, k) for k in kelas],
                "Probabilitas": probabilitas * 100,
            }
        ).sort_values("Probabilitas", ascending=False)

        st.dataframe(
            tabel,
            hide_index=True,
            width="stretch",
            column_config={
                "Probabilitas": st.column_config.ProgressColumn(
                    "Probabilitas",
                    min_value=0,
                    max_value=100,
                    format="%.1f%%",
                )
            },
        )

    if pakai_lime:
        st.subheader("Penjelasan model (LIME)")
        with st.spinner(
            "Menghitung penjelasan LIME. Proses ini dapat memerlukan beberapa menit..."
        ):
            penjelasan = jelaskan_lime(
                model, wajah, mean, indeks, jumlah_sampel
            )

        kolom_a, kolom_b = st.columns(2, gap="large")
        kolom_a.image(wajah, caption="Gambar masukan", width="stretch")
        kolom_b.image(
            penjelasan,
            caption="Area yang memengaruhi prediksi",
            width="stretch",
            clamp=True,
        )
        st.caption(
            "Area hijau menunjukkan bagian yang mendukung prediksi, "
            "sedangkan area merah menunjukkan bagian yang menentang prediksi."
        )


# ---------------------------------------------------------------------
# Halaman utama Streamlit
# ---------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Pengenalan Emosi Wajah",
        page_icon="🙂",
        layout="centered",
    )

    with st.sidebar:
        st.header("Tentang")
        st.write(
            "Aplikasi ini mengenali tujuh kelas ekspresi wajah: marah, jijik, "
            "takut, senang, netral, sedih, dan terkejut."
        )
        st.markdown(
            "- **Model:** VGG-Face (transfer learning)\n"
            "- **Dataset:** FER2013\n"
            f"- **Akurasi data uji:** {AKURASI_UJI}\n"
            "- **XAI:** LIME"
        )
        st.caption("Tugas Explainable AI, Kelompok 1")

        st.divider()
        st.subheader("Penjelasan model")
        pakai_lime = st.toggle("Tampilkan penjelasan LIME")
        jumlah_sampel = st.slider(
            "Jumlah sampel LIME",
            min_value=100,
            max_value=500,
            value=150,
            step=50,
            disabled=not pakai_lime,
            help="Semakin banyak sampel, proses penjelasan dapat semakin lama.",
        )

    st.title("Pengenalan Emosi Wajah")
    st.write(
        "Unggah foto atau ambil gambar melalui kamera untuk memperkirakan "
        "kelas ekspresi wajah."
    )

    try:
        model, config = muat_model()
    except Exception as exc:
        st.error("Aplikasi belum berhasil menyiapkan model.")
        st.warning(
            "Periksa apakah `model_config.json` tersedia di GitHub dan "
            "`HF_REPO` sudah diatur pada Streamlit Secrets."
        )
        with st.expander("Detail kesalahan"):
            st.code(f"{type(exc).__name__}: {exc}")
        st.stop()

    tab_unggah, tab_kamera = st.tabs(["Unggah gambar", "Kamera"])

    with tab_unggah:
        file_gambar = st.file_uploader(
            "Pilih foto wajah",
            type=["jpg", "jpeg", "png"],
        )
        if file_gambar is not None:
            tampilkan_hasil(
                buka_gambar(file_gambar),
                model,
                config,
                pakai_lime,
                jumlah_sampel,
            )

    with tab_kamera:
        foto = st.camera_input("Ambil foto")
        if foto is not None:
            tampilkan_hasil(
                buka_gambar(foto),
                model,
                config,
                pakai_lime,
                jumlah_sampel,
            )

    st.divider()
    st.caption(
        "Hasil merupakan perkiraan model, bukan penilaian psikologis atau "
        "kepastian mengenai emosi internal seseorang. Pencahayaan yang cukup "
        "dan wajah menghadap kamera dapat membantu kualitas prediksi."
    )


if __name__ == "__main__":
    main()
