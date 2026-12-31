# 📈 Stock Price Prediction using Machine Learning in Python

**Prediksi Arah Harga Saham Tesla menggunakan Machine Learning | 機械学習によるテスラ株価の騰落予測**

[🇮🇩 Bahasa Indonesia](#bahasa-indonesia) | [🇯🇵 日本語](#%E6%97%A5%E6%9C%AC%E8%AA%9E)

---

<a id="bahasa-indonesia"></a>

## 🇮🇩 Bahasa Indonesia

### Ringkasan Proyek

Proyek ini mendemonstrasikan alur kerja *machine learning* dasar menggunakan Python untuk memprediksi apakah harga penutupan (`Close`) saham **Tesla** pada hari berikutnya akan **naik (`1`)** atau **tidak naik (`0`)**. Implementasi berada di dalam file notebook `1Stock_Price_Prediction_using_Machine_Learning_in_Python.ipynb`.

### Dataset

* **File**: `Tesla.csv` (dimuat dari path `/content/Tesla.csv`)
* **Ukuran**: `1.692` baris × `7` kolom (`Date`, `Open`, `High`, `Low`, `Close`, `Volume`, `Adj Close`)
* **Data hilang (*missing values*)**: `0` pada seluruh kolom
* **Rentang harga `Close`**: Minimum `$15.80` hingga maksimum `$286.04` (rata-rata `$132.43`)
* Kolom `Adj Close` dihapus karena seluruh nilainya identik dengan kolom `Close` pada semua 1.692 baris.

### Teknologi & Library

* **Pengolahan Data**: `numpy`, `pandas`
* **Visualisasi**: `matplotlib`, `seaborn`
* **Pemodelan & Evaluasi**: `scikit-learn` (`StandardScaler`, `train_test_split`, `LogisticRegression`, `SVC`, `metrics`, `ConfusionMatrixDisplay`), `xgboost` (`XGBClassifier`)

### Alur Kerja Notebook

1. **Import Library & Pemuatan Data** — Memuat `Tesla.csv` dan memeriksa struktur data menggunakan `head()`, `shape`, `describe()`, dan `info()`.
2. **Pembersihan Data** — Memastikan tidak ada *missing values* dan menghapus kolom `Adj Close` yang duplikat dengan `Close`.
3. **Exploratory Data Analysis (EDA)** —
   * Memvisualisasikan tren harga penutupan (`Close`), distribusi fitur (`distplot`), dan *outlier* (`boxplot`).
   * Memecah kolom `Date` menjadi `day`, `month`, dan `year`.
   * Menambahkan fitur `is_quarter_end` (`1` jika bulan kelipatan 3, selain itu `0`).
   * Rata-rata harga penutupan sedikit lebih tinggi pada akhir kuartal (`$135.67` vs `$130.80`), sementara rata-rata volume perdagangan lebih rendah (`~3.89M` vs `~4.46M`).
4. **Feature Engineering & Target** —
   * `open-close`: selisih `Open - Close`
   * `low-high`: selisih `Low - High`
   * `target`: `1` jika `Close` hari berikutnya lebih tinggi dari hari ini, selain itu `0`
   * Memeriksa distribusi target (*pie chart*) dan korelasi antar fitur (*heatmap* untuk korelasi `> 0.9`).
5. **Pembagian Data & Normalisasi** — Menggunakan 3 fitur (`open-close`, `low-high`, `is_quarter_end`), menormalisasi dengan `StandardScaler()`, lalu membagi data 90:10 (`random_state=2022`): `1.522` data latih dan `170` data validasi.
6. **Pelatihan & Evaluasi Model** — Melatih 3 model klasifikasi dan mengevaluasinya menggunakan metrik `roc_auc_score`, lalu menampilkan *confusion matrix* untuk `LogisticRegression`.

### Hasil Evaluasi Model

> **Catatan:** Pada kode notebook, label output bertuliskan `Training Accuracy` dan `Validation Accuracy`, tetapi metrik yang dihitung sebenarnya adalah **ROC-AUC Score** (`metrics.roc_auc_score`).

| Model | Training (ROC-AUC) | Validation (ROC-AUC) | Catatan |
| :--- | :---: | :---: | :--- |
| `LogisticRegression()` | `0.5192` | `0.5435` | Cukup stabil, sedikit di atas tebakan acak (`0.5`) |
| `SVC(kernel='poly', probability=True)` | `0.4717` | `0.4468` | Performa di bawah tebakan acak pada kedua set |
| `XGBClassifier()` | `0.9645` | `0.5730` | Skor validasi tertinggi, namun mengalami *overfitting* kuat |

### Cara Menjalankan

1. Siapkan file dataset `Tesla.csv` dan sesuaikan path pada sel pemuatan data (misalnya dari `/content/Tesla.csv` jika dijalankan secara lokal).
2. Pasang dependensi yang diperlukan:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn xgboost jupyter
   ```
3. Jalankan notebook:

   ```bash
   jupyter notebook 1Stock_Price_Prediction_using_Machine_Learning_in_Python.ipynb
   ```

### Catatan & Pengembangan Lanjutan

* **Data deret waktu (*time series*)**: `train_test_split` acak dan *scaling* sebelum pemisahan data dapat menyebabkan *data leakage* pada skenario nyata. Disarankan menggunakan pembagian kronologis (`TimeSeriesSplit`) dan melakukan `fit_transform` hanya pada data latih.
* **Peringatan**: Proyek ini dibuat untuk tujuan pembelajaran *machine learning* dan bukan merupakan saran investasi atau keuangan.

---

<a id="日本語"></a>

## 🇯🇵 日本語

### プロジェクト概要

このプロジェクトでは、Python と機械学習を用いて、**テスラ（Tesla）** の翌日終値（`Close`）が**上昇するか（`1`）**、\*\*上昇しないか（`0`）\*\*を予測する基本的なワークフローを実装しています。すべてのコードは `1Stock_Price_Prediction_using_Machine_Learning_in_Python.ipynb` に含まれています。

### データセット

* **ファイル**: `Tesla.csv`（ノートブック内では `/content/Tesla.csv` から読み込み）
* **サイズ**: `1,692` 行 × `7` 列（`Date`, `Open`, `High`, `Low`, `Close`, `Volume`, `Adj Close`）
* **欠損値**: 全列で `0` 件
* **終値（`Close`）の範囲**: 最小 `$15.80` 〜 最大 `$286.04`（平均 `$132.43`）
* `Adj Close` 列は全 1,692 行で `Close` 列と完全に同一だったため削除しています。

### 使用ライブラリ

* **データ処理**: `numpy`, `pandas`
* **可視化**: `matplotlib`, `seaborn`
* **モデリング・評価**: `scikit-learn`（`StandardScaler`, `train_test_split`, `LogisticRegression`, `SVC`, `metrics`, `ConfusionMatrixDisplay`）, `xgboost`（`XGBClassifier`）

### ノートブックの処理フロー

1. **ライブラリのインポートとデータ読み込み** — `Tesla.csv` を読み込み、`head()`・`shape`・`describe()`・`info()` でデータ構造を確認します。
2. **データクリーニング** — 欠損値がないことを確認し、`Close` と重複する `Adj Close` 列を削除します。
3. **探索的データ分析（EDA）** —
   * 終値（`Close`）の推移、各数値特徴量の分布（`distplot`）、外れ値（`boxplot`）を可視化します。
   * `Date` 列を `day`・`month`・`year` に分割します。
   * 四半期末フラグ `is_quarter_end`（3の倍数月なら `1`、それ以外は `0`）を作成します。
   * 四半期末の月は平均終値がやや高く（`$135.67` vs `$130.80`）、平均出来高はやや低い傾向（`約3.89M` vs `約4.46M`）が確認できます。
4. **特徴量エンジニアリングと目的変数** —
   * `open-close`: `Open - Close`
   * `low-high`: `Low - High`
   * `target`: 翌日の `Close` が当日より高ければ `1`、それ以外は `0`
   * 円グラフで目的変数の比率を確認し、相関 `> 0.9` のヒートマップを表示します。
5. **データ分割と標準化** — 3つの特徴量（`open-close`, `low-high`, `is_quarter_end`）を `StandardScaler()` で標準化し、90:10（`random_state=2022`）で学習データ `1,522` 件・検証データ `170` 件に分割します。
6. **モデル学習・評価** — 3種類の分類モデルを学習し、`roc_auc_score` で評価します。最後に `LogisticRegression` の混同行列（`ConfusionMatrixDisplay`）を表示します。

### モデル評価結果

> **注記:** ノートブックの出力ラベルは `Training Accuracy` / `Validation Accuracy` となっていますが、実際に計算されている指標は **ROC-AUC スコア**（`metrics.roc_auc_score`）です。

| モデル | 学習スコア (ROC-AUC) | 検証スコア (ROC-AUC) | 備考 |
| :--- | :---: | :---: | :--- |
| `LogisticRegression()` | `0.5192` | `0.5435` | 比較的安定しているが、ランダム予測（`0.5`）をわずかに上回る程度 |
| `SVC(kernel='poly', probability=True)` | `0.4717` | `0.4468` | 学習・検証ともにランダム予測を下回る |
| `XGBClassifier()` | `0.9645` | `0.5730` | 検証スコアは最高だが、強い過学習（オーバーフィッティング）が見られる |

### 実行方法

1. `Tesla.csv` を用意し、必要に応じて読み込みパス（デフォルト: `/content/Tesla.csv`）をローカル環境に合わせて変更します。
2. 必要なパッケージをインストールします:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn xgboost jupyter
   ```
3. ノートブックを起動します:

   ```bash
   jupyter notebook 1Stock_Price_Prediction_using_Machine_Learning_in_Python.ipynb
   ```

### 注意点・今後の改善案

* **時系列データの扱い**: ランダム分割（`train_test_split`）および分割前のスケーリングは、実運用ではデータリークの原因になります。時系列に沿った分割（`TimeSeriesSplit`）や、学習データのみでスケーラーを `fit` する構成が推奨されます。
* **免責事項**: 本プロジェクトは機械学習の学習目的で作成されたものであり、投資助言を目的としたものではありません。