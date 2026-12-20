# Eksperimen_SML_Akhmad-Hidayat

[![Automated Data Preprocessing](https://github.com/arunikadev/Eksperimen_SML_Akhmad-Hidayat/actions/workflows/preprocessing.yml/badge.svg)](https://github.com/arunikadev/Eksperimen_SML_Akhmad-Hidayat/actions/workflows/preprocessing.yml)
![Python 3.12.7](https://img.shields.io/badge/Python-3.12.7-3776AB?logo=python&logoColor=white)
![pandas 2.2.3](https://img.shields.io/badge/pandas-2.2.3-150458?logo=pandas&logoColor=white)
![scikit-learn 1.5.2](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)

Repositori eksperimen data (*Exploratory Data Analysis* dan *preprocessing* manual) serta pipeline otomatisasi *preprocessing* berbasis Python dan **GitHub Actions** untuk dataset **Telco Customer Churn**. Repositori ini merupakan bagian dari proyek **Membangun Sistem Machine Learning (Dicoding), Kriteria 1**, yang menghasilkan dataset siap latih untuk pipeline pelatihan CI di [Workflow-CI](https://github.com/arunikadev/Workflow-CI).

## Ringkasan Dataset

- **Sumber**: Telco Customer Churn (IBM Sample Data)
- **Target**: `Churn` (klasifikasi biner: `1` = Churn / `Yes`, `0` = Tidak Churn / `No`)
- **Data mentah** (`telco_churn_raw/Telco-Customer-Churn.csv`): 7.043 baris, 21 kolom (5.174 `No`, 1.869 `Yes`, dengan 11 nilai kosong/non-numerik pada `TotalCharges`)
- **Data hasil preprocessing**:
  - `telco_churn_preprocessed.csv`: 7.021 baris, 34 kolom (33 fitur + `Churn`, 22 baris duplikat dihapus setelah membuang `customerID`, 0 nilai hilang, rasio kelas `73,55%` kelas `0` dan `26,45%` kelas `1`)
  - `train_data.csv`: 5.616 baris, 34 kolom (80% *stratified split*)
  - `test_data.csv`: 1.405 baris, 34 kolom (20% *stratified split*)

## Struktur Repositori

```text
Eksperimen_SML_Akhmad-Hidayat/
├── .github/
│   └── workflows/
│       └── preprocessing.yml                       # Workflow GitHub Actions untuk preprocessing otomatis
├── telco_churn_raw/
│   └── Telco-Customer-Churn.csv                    # Dataset mentah
├── preprocessing/
│   ├── Eksperimen_Akhmad-Hidayat.ipynb             # Notebook EDA dan eksperimen preprocessing manual
│   ├── automate_Akhmad-Hidayat.py                  # Skrip pipeline preprocessing otomatis
│   └── telco_churn_preprocessing/
│       ├── telco_churn_preprocessed.csv            # Dataset gabungan hasil preprocessing
│       ├── train_data.csv                          # Split data latih
│       └── test_data.csv                           # Split data uji
├── requirements.txt                                # Daftar dependensi Python
└── README.md
```

## Tahapan Pipeline Preprocessing

Tahapan yang dieksplorasi di [`preprocessing/Eksperimen_Akhmad-Hidayat.ipynb`](preprocessing/Eksperimen_Akhmad-Hidayat.ipynb) diimplementasikan ulang secara modular di [`preprocessing/automate_Akhmad-Hidayat.py`](preprocessing/automate_Akhmad-Hidayat.py):

| Tahap | Fungsi | Ringkasan Proses |
| :--- | :--- | :--- |
| 1. Pemuatan data | `load_dataset` | Membaca berkas CSV mentah dari `telco_churn_raw/`. |
| 2. Pembersihan dasar | `handle_missing_and_duplicates` | Menghapus kolom `customerID`, mengonversi `TotalCharges` ke tipe numerik, mengisi nilai kosong dengan median, lalu menghapus baris duplikat. |
| 3. Penanganan outlier | `handle_outliers` | Membatasi nilai ekstrem pada `tenure`, `MonthlyCharges`, dan `TotalCharges` menggunakan batas 1,5 x IQR (*clipping*). |
| 4. Binning fitur | `bin_features` | Membentuk fitur kategori `tenure_group` dengan rentang `0-12`, `13-24`, `25-48`, dan `49-72` bulan. |
| 5. Encoding | `encode_features` | Memetakan `Churn` (`Yes` -> `1`, `No` -> `0`), menerapkan *one-hot encoding* (`drop_first=True`) pada fitur kategorikal, dan menormalisasi nama kolom. |
| 6. Split dan scaling | `split_and_scale` | Melakukan *stratified train/test split* (80:20, `random_state=42`) dan menerapkan `StandardScaler` yang di-*fit* hanya pada data latih untuk mencegah *data leakage*. |

## Menjalankan Secara Lokal

### 1. Instalasi Dependensi

Disarankan menggunakan Python `3.12.7`:

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Jalankan Skrip Preprocessing Otomatis

Dengan argumen default:

```bash
python preprocessing/automate_Akhmad-Hidayat.py
```

Atau dengan argumen kustom:

```bash
python preprocessing/automate_Akhmad-Hidayat.py \
  --raw-path telco_churn_raw/Telco-Customer-Churn.csv \
  --output-dir preprocessing/telco_churn_preprocessing \
  --test-size 0.2 \
  --random-state 42
```

| Argumen | Nilai Default | Keterangan |
| :--- | :--- | :--- |
| `--raw-path` | `telco_churn_raw/Telco-Customer-Churn.csv` | Lokasi dataset mentah |
| `--output-dir` | `preprocessing/telco_churn_preprocessing` | Direktori penyimpanan keluaran CSV |
| `--test-size` | `0.2` | Proporsi data uji |
| `--random-state` | `42` | Seed untuk *stratified split* |

## Otomatisasi dengan GitHub Actions

Workflow [`.github/workflows/preprocessing.yml`](.github/workflows/preprocessing.yml) berjalan otomatis pada setiap `push` ke branch `main` (di luar direktori `preprocessing/telco_churn_preprocessing/**`) atau melalui pemicuan manual `workflow_dispatch`:

1. Menyiapkan Python `3.12.7` pada `ubuntu-24.04` dan menginstal `requirements.txt`.
2. Menjalankan `python preprocessing/automate_Akhmad-Hidayat.py`.
3. Memverifikasi bahwa tidak ada nilai hilang (*missing values*) pada `train_data.csv` dan `test_data.csv` serta mencetak dimensi tiap dataset.
4. Mengunggah hasil ke **GitHub Actions Artifacts** (`telco-churn-preprocessed-dataset`) dan melakukan commit otomatis jika terdapat perubahan data dengan penanda `[skip ci]`.

## Repositori Terkait

- **Workflow CI Pelatihan Model (MLflow Project)**: [arunikadev/Workflow-CI](https://github.com/arunikadev/Workflow-CI)
