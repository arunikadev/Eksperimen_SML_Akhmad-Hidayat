# Eksperimen_SML_Akhmad-Hidayat

Repositori ini berisi eksperimen awal (EDA dan preprocessing manual) serta otomatisasi preprocessing data untuk proyek akhir kelas **Membangun Sistem Machine Learning (Dicoding)**.

## Dataset
- **Nama**: Telco Customer Churn (IBM Sample Data)
- **Target**: `Churn` (klasifikasi biner: `1` = Churn, `0` = Tidak Churn)
- **Jumlah data mentah**: 7.043 baris, 21 kolom

## Struktur Repositori
```text
Eksperimen_SML_Akhmad-Hidayat/
├── .github/workflows/preprocessing.yml
├── telco_churn_raw/
│   └── Telco-Customer-Churn.csv
├── preprocessing/
│   ├── Eksperimen_Akhmad-Hidayat.ipynb
│   ├── automate_Akhmad-Hidayat.py
│   └── telco_churn_preprocessing/
│       ├── telco_churn_preprocessed.csv
│       ├── train_data.csv
│       └── test_data.csv
├── requirements.txt
└── README.md
```

## Menjalankan Otomatisasi Preprocessing
```bash
pip install -r requirements.txt
python preprocessing/automate_Akhmad-Hidayat.py
```
