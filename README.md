# Aplikasi Pengenalan Emosi Wajah — Streamlit

Aplikasi klasifikasi tujuh ekspresi wajah menggunakan model VGG-Face hasil transfer learning pada dataset FER2013. Aplikasi mendukung unggah gambar, kamera, probabilitas tujuh kelas, dan penjelasan prediksi menggunakan LIME.

## 1. Struktur proyek

```text
streamlit_emosi/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
└── model/
    ├── model_config.json
    └── emosi_vggface.h5   # opsional untuk lokal; tidak diunggah ke GitHub
```

**Pembagian penyimpanan untuk hosting:**

| File | Lokasi |
|---|---|
| `app.py` | GitHub |
| `requirements.txt` | GitHub |
| `README.md` | GitHub |
| `.gitignore` | GitHub |
| `.streamlit/config.toml` | GitHub |
| `model/model_config.json` | GitHub |
| `emosi_vggface.h5` | Hugging Face Hub |

File `model_config.json` tetap di GitHub karena ukurannya kecil. Hanya file model `.h5` yang disimpan di Hugging Face Hub. Saat aplikasi berjalan, `app.py` akan mengunduh model tersebut secara otomatis.

## 2. Menyiapkan file model

Pastikan file `model_config.json` hasil notebook berada di folder `model/`. File tersebut berisi:
- `img_size`
- `mean_rgb`
- `class_names`

Untuk menjalankan aplikasi secara lokal, kamu boleh menaruh `emosi_vggface.h5` di folder `model/`. Aplikasi akan menggunakan model lokal terlebih dahulu jika file tersebut ditemukan.

Untuk hosting, file `.h5` tidak perlu dimasukkan ke GitHub. Unggah file itu ke Hugging Face Hub mengikuti langkah pada bagian 4.

## 3. Menjalankan aplikasi secara lokal

Gunakan versi Python yang kompatibel dengan TensorFlow 2.21. Periksa ketersediaan versi Python yang didukung oleh paket TensorFlow di lingkungan yang digunakan.

### Windows

```powershell
cd streamlit_emosi
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### macOS / Linux

```bash
cd streamlit_emosi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

Buka alamat `http://localhost:8501`.

Jika model tidak disimpan secara lokal, atur `HF_REPO` dan, jika diperlukan, `HF_TOKEN` melalui environment variable atau file `.streamlit/secrets.toml` lokal.

Contoh `.streamlit/secrets.toml`:

```toml
HF_REPO = "USERNAME/emosi-vggface"
# HF_TOKEN = "hf_xxxxxxxxxxxxxxxxx"  # hanya jika repository private
```

Jangan unggah `secrets.toml` ke GitHub. File ini sudah dimasukkan ke `.gitignore`.

## 4. Mengunggah model ke Hugging Face Hub

### 4.1 Buat repository model

1. Masuk ke [Hugging Face](https://huggingface.co/).
2. Buat akun atau login.
3. Pilih **New → Model**.
4. Buat repository, misalnya `USERNAME/emosi-vggface`.
5. Pilih repository **Public** jika model boleh diakses publik. Jika memilih **Private**, aplikasi Streamlit membutuhkan token dengan izin baca.
6. Pastikan nama repository yang dibuat dicatat karena akan dipakai pada `HF_REPO`.

### 4.2 Upload file model

Unggah hanya file `emosi_vggface.h5` ke direktori utama repository Hugging Face. Nama file harus sama persis dengan nama yang dipakai aplikasi.

Kamu dapat mengunggah melalui halaman repository Hugging Face (**Add file → Upload files**) atau dari Google Colab menggunakan kode berikut.

```python
!pip install -q huggingface_hub

from huggingface_hub import HfApi
from google.colab import userdata

# Simpan token Hugging Face bertipe Write pada Colab Secrets
HF_TOKEN = userdata.get("HF_TOKEN")

# Ganti dengan lokasi file model yang sebenarnya di Google Colab
MODEL_PATH = "/content/emosi_vggface.h5"

REPO_ID = "USERNAME/emosi-vggface"

api = HfApi(token=HF_TOKEN)

api.upload_file(
    path_or_fileobj=MODEL_PATH,
    path_in_repo="emosi_vggface.h5",
    repo_id=REPO_ID,
    repo_type="model",
)

print("Upload model selesai.")
```

Ganti `MODEL_PATH` dengan lokasi aktual file `.h5` dari notebook dan ganti `REPO_ID` dengan nama repository milikmu. Jangan menuliskan token langsung di notebook yang akan dibagikan atau diunggah ke GitHub.

Setelah upload, pastikan file `emosi_vggface.h5` terlihat pada halaman utama repository Hugging Face.

## 5. Mengunggah kode aplikasi ke GitHub

Pastikan file `emosi_vggface.h5` tidak berada dalam staging Git. File tersebut tidak boleh ikut di-push karena ukurannya besar.

Dari terminal pada folder proyek:

```bash
git init
git add .
git status
```

Periksa bahwa `model/emosi_vggface.h5` tidak muncul dalam daftar file yang akan di-commit. Jika sebelumnya file model pernah masuk tracking Git, jalankan:

```bash
git rm --cached model/emosi_vggface.h5
```

Kemudian lanjutkan:

```bash
git add .
git commit -m "Aplikasi klasifikasi emosi wajah dengan Streamlit"
git branch -M main
git remote add origin https://github.com/USERNAME/NAMA-REPO.git
git push -u origin main
```

Ganti URL remote dengan repository GitHub milikmu. Jika remote sudah pernah ditambahkan, tidak perlu menjalankan `git remote add origin` lagi.

## 6. Deploy ke Streamlit Community Cloud

1. Buka [Streamlit Community Cloud](https://share.streamlit.io/).
2. Login menggunakan akun GitHub.
3. Pilih **Create app**.
4. Pilih repository GitHub, branch `main`, dan file utama `app.py`.
5. Pada pengaturan lanjutan, pilih versi Python yang kompatibel dengan dependensi di `requirements.txt`.
6. Buka bagian **Secrets** dan masukkan:

Untuk repository Hugging Face **Public**:

```toml
HF_REPO = "USERNAME/emosi-vggface"
```

Untuk repository Hugging Face **Private**:

```toml
HF_REPO = "USERNAME/emosi-vggface"
HF_TOKEN = "hf_xxxxxxxxxxxxxxxxx"
```

`HF_TOKEN` harus merupakan token Hugging Face yang memiliki izin membaca repository private tersebut. Simpan token hanya di Streamlit Secrets, bukan di kode aplikasi atau GitHub.

7. Klik **Deploy**.

Saat aplikasi pertama kali memuat model, `hf_hub_download()` mengambil file `.h5` dari Hugging Face Hub. File yang sudah diunduh akan menggunakan cache Hugging Face pada lingkungan aplikasi. `st.cache_resource` membantu agar model tidak diunduh dan dimuat ulang pada setiap rerun selama resource cache masih tersedia.

## 7. Cara kerja pemuatan model

`app.py` menggunakan urutan berikut:

1. Memeriksa apakah `model/emosi_vggface.h5` tersedia secara lokal.
2. Jika tersedia, aplikasi memuat model lokal.
3. Jika tidak tersedia, aplikasi membaca `HF_REPO` dari Streamlit Secrets atau environment variable.
4. Aplikasi mengunduh `emosi_vggface.h5` melalui `hf_hub_download()`.
5. File `model_config.json` dibaca dari folder `model/` di repository GitHub.
6. TensorFlow memuat model dan aplikasi siap menerima gambar.

Dengan demikian, file model tidak perlu dimasukkan ke repository GitHub.

## 8. Fitur aplikasi

- Unggah foto berformat JPG, JPEG, atau PNG.
- Mengambil gambar melalui kamera.
- Deteksi wajah menggunakan Haar Cascade.
- Preprocessing gambar menjadi input model 224 × 224 × 3.
- Prediksi tujuh kelas ekspresi wajah.
- Menampilkan probabilitas setiap kelas.
- Penjelasan lokal menggunakan LIME secara opsional.

## 9. Catatan deployment dan troubleshooting

| Kendala | Pemeriksaan / solusi |
|---|---|
| `HF_REPO belum diatur` | Isi `HF_REPO` pada Streamlit Secrets. |
| Repository atau file tidak ditemukan | Periksa ejaan `USERNAME/nama-repository` dan pastikan `emosi_vggface.h5` berada di direktori utama repo. |
| Repository private tidak dapat diakses | Tambahkan `HF_TOKEN` dengan izin baca ke Streamlit Secrets. |
| `model_config.json` tidak ditemukan | Pastikan file tersebut ikut di-push di folder `model/` pada GitHub. |
| Model gagal dimuat | Periksa integritas file H5 dan kecocokan versi TensorFlow/tf-keras dengan lingkungan training. |
| Aplikasi kehabisan memori | Model berukuran besar dan TensorFlow memerlukan memori tambahan saat memuat model. Periksa penggunaan RAM dan batas resource hosting. Pertimbangkan layanan hosting dengan RAM lebih besar jika batas Streamlit Community Cloud tidak mencukupi. |
| Download model lama | Tunggu proses download pertama selesai. Setelah itu, cache dapat digunakan selama lingkungan dan cache masih tersedia. |
| LIME lama | LIME melakukan inferensi berulang. Kurangi jumlah sampel pada sidebar untuk mempercepat proses. |
| Kamera tidak aktif | Kamera browser memerlukan izin pengguna dan konteks localhost atau HTTPS. |

Catatan: cache unduhan tidak dijamin bertahan setelah lingkungan hosting dibuat ulang atau dihapus. Jika cache hilang, model akan diunduh kembali dari Hugging Face.

## 10. Mengubah konfigurasi aplikasi

- Akurasi yang ditampilkan di sidebar: ubah `AKURASI_UJI` pada `app.py`.
- Nama repository Hugging Face: ubah `HF_REPO` pada Streamlit Secrets.
- Nama file model: secara default `emosi_vggface.h5`; dapat diubah melalui `HF_FILENAME`.
- Versi/branch repository model: secara default `main`; dapat diubah melalui `HF_REVISION`.
- Warna tema: ubah `.streamlit/config.toml`.
