"""
ale_core.py
-----------
Modul inti penelitian ALE: pemuatan data, pelatihan model
(Ridge, Gradient Boosting, Random Forest, CatBoost), evaluasi,
feature importance lintas-model, dan algoritma ALE 1 dimensi.

Semua fungsi di sini murni komputasi - tidak ada visualisasi.
Dapat diimpor dari script lain atau diuji secara mandiri.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None


# =========================================================
# A. PEMUATAN DAN EKSPLORASI DATA
# =========================================================

def load_dataset(csv_path: str) -> pd.DataFrame:
    """
    Memuat dataset CSV dan menampilkan informasi dasar.

    Parameter
    ---------
    csv_path : str - path lengkap ke file CSV

    Kembalikan
    ----------
    df : DataFrame berisi seluruh data
    """
    df = pd.read_csv(csv_path)
    print("=" * 58)
    print("  ANALISIS PENGARUH MEDIA SOSIAL TERHADAP KESEHATAN")
    print("  MENTAL MENGGUNAKAN ACCUMULATED LOCAL EFFECTS (ALE)")
    print("=" * 58)
    print("\nInformasi Dataset:")
    print(f"  - Total Responden (Baris) : {df.shape[0]}")
    print(f"  - Total Kolom             : {df.shape[1]}")
    print(f"  - Nilai Hilang            : {df.isnull().sum().sum()}")
    print(f"  - Baris Duplikat          : {df.duplicated().sum()}")
    return df


def descriptive_stats(df: pd.DataFrame,
                      key_vars: list = None) -> pd.DataFrame:
    """
    Menghitung statistik deskriptif (Min, Max, Mean, SD)
    untuk variabel-variabel kunci.

    Parameter
    ---------
    df       : DataFrame sumber data
    key_vars : list nama kolom; default = target + 4 indikator medsos

    Kembalikan
    ----------
    desc_df : DataFrame berisi statistik deskriptif
    """
    if key_vars is None:
        key_vars = [
            'mood_disorder',
            'social_media_sleep',
            'focus_quality',
            'compare_with_others',
            'sad_content_feed',
        ]

    rows = []
    for col in key_vars:
        rows.append({
            'Variabel': col,
            'Min'     : int(df[col].min()),
            'Max'     : int(df[col].max()),
            'Mean'    : round(df[col].mean(), 2),
            'SD'      : round(df[col].std(), 2),
        })
    desc_df = pd.DataFrame(rows)
    print("\n--- Statistik Deskriptif Variabel Kunci ---")
    print(desc_df.to_string(index=False))
    print()
    return desc_df


def prepare_features(df: pd.DataFrame,
                     target_col: str = 'mood_disorder'):
    """
    Memisahkan fitur (X) dan target (y) dari DataFrame.

    Catatan: Seluruh 31 kolom independen diikutsertakan —
    termasuk anxious_stressed & nervous_anxious — karena
    merupakan bagian sah dari data swalaporan responden.

    Parameter
    ---------
    df         : DataFrame sumber
    target_col : nama kolom target (default 'mood_disorder')

    Kembalikan
    ----------
    X : DataFrame fitur (31 kolom)
    y : Series target
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series,
               test_size: float = 0.2,
               random_state: int = 42):
    """
    Membagi data menjadi set latih dan uji (80:20, seed 42).

    Catatan metodologis:
    - Tidak menggunakan stratifikasi (target numerik kontinu).
    - Pembagian tunggal dipilih untuk konsistensi pelaporan
      antar seluruh model pada dataset berukuran 513 sampel.

    Parameter
    ---------
    test_size    : proporsi data uji (default 0.2 = 20%)
    random_state : seed acak (default 42)

    Kembalikan
    ----------
    X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"Jumlah Data Latih : {X_train.shape[0]} sampel "
          f"({int((1 - test_size) * 100)}%)")
    print(f"Jumlah Data Uji   : {X_test.shape[0]} sampel "
          f"({int(test_size * 100)}%)")
    print(f"Random State      : {random_state}\n")
    return X_train, X_test, y_train, y_test


# =========================================================
# B. PELATIHAN DAN EVALUASI MODEL
# =========================================================

def build_models(include_catboost: bool = True) -> dict:
    """
    Mendefinisikan empat model regresi beserta hiperparameternya.

    Hiperparameter eksplisit:
    - Ridge Regression : alpha=1.0 + StandardScaler via Pipeline
                         (zero data leakage)
    - Gradient Boosting: n_estimators=100, learning_rate=0.05, random_state=42
    - Random Forest    : n_estimators=300, random_state=42
    - CatBoost         : iterations=300, learning_rate=0.05, depth=6,
                         random_seed=42, verbose=0
                         (symmetric/oblivious trees + ordered boosting)

    Parameter
    ---------
    include_catboost : bool - sertakan CatBoostRegressor (default True)

    Kembalikan
    ----------
    dict berisi {nama_model: objek_model}
    """
    models = {
        'Ridge Regression': make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0),
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            random_state=42,
        ),
        'Random Forest': RandomForestRegressor(
            n_estimators=300,
            random_state=42,
        ),
    }

    if include_catboost:
        if CatBoostRegressor is None:
            raise ImportError(
                "Library 'catboost' belum terpasang. "
                "Pasang terlebih dahulu dengan perintah:\n"
                "  pip install catboost"
            )
        models['CatBoost'] = CatBoostRegressor(
            iterations=300,
            learning_rate=0.05,
            depth=6,
            random_seed=42,
            verbose=0,
        )

    return models


def train_and_evaluate(models: dict,
                       X_train, X_test,
                       y_train, y_test) -> pd.DataFrame:
    """
    Melatih seluruh model pada data latih dan mengevaluasi
    kinerjanya (RMSE, MAE, dan R²) pada data uji.

    Parameter
    ---------
    models  : dict dari build_models()
    X_train, X_test, y_train, y_test : hasil split_data()

    Kembalikan
    ----------
    eval_df : DataFrame hasil evaluasi, diurutkan RMSE terkecil
    """
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = np.asarray(model.predict(X_test), dtype=float).ravel()
        rmse   = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae    = float(mean_absolute_error(y_test, y_pred))
        r2     = float(r2_score(y_test, y_pred))
        results.append({
            'Model': name,
            'RMSE' : rmse,
            'MAE'  : mae,
            'R²'   : r2,
        })

    eval_df = (pd.DataFrame(results)
               .sort_values(by='RMSE', ascending=True)
               .reset_index(drop=True))

    print("--- Kinerja Model pada Data Uji ---")
    print(eval_df.to_string(
        index=False,
        float_format=lambda v: f"{v:.4f}",
    ))
    print()
    return eval_df


def get_best_model(models: dict, eval_df: pd.DataFrame):
    """
    Mengambil objek model terbaik berdasarkan RMSE terkecil.

    Kembalikan
    ----------
    best_name  : str nama model terbaik
    best_model : objek model terlatih
    """
    best_name  = eval_df.iloc[0]['Model']
    best_model = models[best_name]
    print(
        f"Model terbaik: {best_name} "
        f"(RMSE={eval_df.iloc[0]['RMSE']:.4f}, "
        f"MAE={eval_df.iloc[0]['MAE']:.4f}, "
        f"R²={eval_df.iloc[0]['R²']:.4f})\n"
    )
    return best_name, best_model


# =========================================================
# C. FEATURE IMPORTANCE GLOBAL (LINTAS-MODEL)
# =========================================================

def get_importance_label(model_name: str) -> str:
    """
    Menentukan label metode feature importance sesuai jenis model.
    """
    name_lower = model_name.lower()
    if 'catboost' in name_lower:
        return 'Feature Importance (PredictionValuesChange)'
    if 'ridge' in name_lower:
        return 'Koefisien Absolut Ternormalisasi'
    return 'Gini Importance'


def compute_feature_importance(model, X: pd.DataFrame,
                               model_name: str = 'Random Forest',
                               top_n: int = 5) -> pd.DataFrame:
    """
    Menghitung Feature Importance global yang dinormalisasi (total = 1.0)
    sehingga konsisten untuk Random Forest, Gradient Boosting,
    CatBoost (yang aslinya berskala 0–100), maupun Ridge Regression.

    Parameter
    ---------
    model      : objek model terlatih
    X          : DataFrame fitur (untuk nama kolom)
    model_name : str nama model (untuk penamaan label output)
    top_n      : jumlah fitur teratas yang dicetak (default 5)

    Kembalikan
    ----------
    fi_df : DataFrame dengan kolom ['Fitur', 'Importance'],
            diurutkan dari yang terbesar (proporsi 0–1)
    """
    if hasattr(model, 'get_feature_importance'):
        # CatBoost mengembalikan skala 0–100 (PredictionValuesChange)
        raw_imp = np.asarray(model.get_feature_importance(), dtype=float)
    elif hasattr(model, 'feature_importances_'):
        # Random Forest / Gradient Boosting (skala 0–1)
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
    elif isinstance(model, Pipeline) and hasattr(model[-1], 'coef_'):
        raw_imp = np.abs(np.asarray(model[-1].coef_, dtype=float).ravel())
    elif hasattr(model, 'coef_'):
        raw_imp = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        raise AttributeError(
            f"Model '{model_name}' tidak mendukung ekstraksi feature importance."
        )

    total = raw_imp.sum()
    norm_imp = raw_imp / total if total > 0 else raw_imp

    label = get_importance_label(model_name)
    fi_df = (
        pd.DataFrame({
            'Fitur'     : X.columns,
            'Importance': norm_imp,
        })
        .sort_values(by='Importance', ascending=False)
        .reset_index(drop=True)
    )

    print(f"--- Top {top_n} Fitur Berdasarkan {label} ({model_name}) ---")
    preview = fi_df.head(top_n).copy()
    preview['Persentase (%)'] = (preview['Importance'] * 100).map(
        lambda v: f"{v:.2f}%"
    )
    print(preview[['Fitur', 'Importance', 'Persentase (%)']].to_string(
        index=False,
        float_format=lambda v: f"{v:.4f}",
    ))
    print()
    return fi_df


def compute_gini_importance(model, X: pd.DataFrame,
                            top_n: int = 5,
                            model_name: str = 'Random Forest') -> pd.DataFrame:
    """
    Wrapper kompatibilitas untuk compute_feature_importance().
    Tetap dipertahankan agar skrip lama tidak rusak.
    """
    return compute_feature_importance(
        model=model,
        X=X,
        model_name=model_name,
        top_n=top_n,
    )


# =========================================================
# D. ALGORITMA ALE 1 DIMENSI
# =========================================================

def compute_ale_1d(model, X_data: pd.DataFrame,
                   feature_name: str,
                   grid_values: list = None) -> dict:
    """
    Menghitung nilai kurva ALE (Accumulated Local Effects)
    satu dimensi untuk fitur berskala Likert (1–5).

    Kompatibel secara model-agnostik dengan Ridge, Gradient Boosting,
    Random Forest, dan CatBoost (hanya memerlukan method .predict).

    Parameter
    ---------
    model        : model terlatih (memiliki .predict)
    X_data       : DataFrame fitur - gunakan data LATIH
    feature_name : str nama kolom fitur yang dianalisis
    grid_values  : list int batas bin (default [1, 2, 3, 4, 5])

    Kembalikan
    ----------
    dict {nilai_skala (int): efek_ALE_terpusat (float)}
    """
    if grid_values is None:
        grid_values = [1, 2, 3, 4, 5]
    grid_values = list(grid_values)

    # -- Validasi input --
    if len(grid_values) < 2 or grid_values != sorted(set(grid_values)):
        raise ValueError(
            "grid_values harus berisi minimal dua nilai unik yang terurut"
        )
    feature_values = X_data[feature_name].dropna()
    if not feature_values.between(grid_values[0], grid_values[-1]).all():
        raise ValueError(
            f"Nilai {feature_name} berada di luar rentang grid_values"
        )

    X_work       = X_data.copy()
    grid_effects = {grid_values[0]: 0.0}
    acc          = 0.0

    # -- Langkah 2–8: Hitung efek lokal per bin dan akumulasi --
    for k in range(1, len(grid_values)):
        z_prev = grid_values[k - 1]
        z_curr = grid_values[k]

        if k == len(grid_values) - 1:
            mask = (
                (X_work[feature_name] >= z_prev) &
                (X_work[feature_name] <= z_curr)
            )
        else:
            mask = (
                (X_work[feature_name] >= z_prev) &
                (X_work[feature_name] <  z_curr)
            )
        sub_df = X_work[mask]

        if len(sub_df) > 0:
            X_high = sub_df.copy()
            X_low  = sub_df.copy()
            X_high[feature_name] = z_curr
            X_low[feature_name]  = z_prev

            pred_high = np.asarray(model.predict(X_high), dtype=float).ravel()
            pred_low  = np.asarray(model.predict(X_low), dtype=float).ravel()
            mean_diff = float(np.mean(pred_high - pred_low))
        else:
            mean_diff = 0.0

        acc += mean_diff
        grid_effects[z_curr] = acc

    # -- Langkah 9–11: Centering berbobot frekuensi empiris --
    value_counts = (
        X_work[feature_name]
        .value_counts(normalize=True)
        .to_dict()
    )
    mean_g = sum(
        grid_effects.get(val, 0.0) * prob
        for val, prob in value_counts.items()
    )

    return {val: float(grid_effects[val] - mean_g) for val in grid_values}


def compute_ale_all(model, X_train: pd.DataFrame,
                    key_features: list,
                    model_name: str = '') -> dict:
    """
    Menghitung dan mencetak ALE untuk daftar fitur kunci,
    lengkap dengan narasi efek tiap skala.

    Parameter
    ---------
    model        : model terlatih
    X_train      : data latih
    key_features : list nama kolom yang dianalisis
    model_name   : str opsional nama model untuk header output

    Kembalikan
    ----------
    ale_all : dict {nama_fitur: dict_ale}
    """
    ale_all = {}
    suffix  = f" - {model_name}" if model_name else ""
    print(f"--- Nilai Kurva ALE (Skala Likert 1–5{suffix}) ---")
    for feat in key_features:
        if feat not in X_train.columns:
            print(f"[PERINGATAN] Kolom '{feat}' tidak ditemukan, dilewati.")
            continue
        ale_res       = compute_ale_1d(model, X_train, feat)
        ale_all[feat] = ale_res
        print(f"\nFitur: {feat}")
        for skala, efek in ale_res.items():
            arah = "meningkatkan" if efek > 0 else "menurunkan"
            print(f"  Skala {skala}: {efek:+.4f}  "
                  f"-> {arah} prediksi sebesar {abs(efek):.4f} unit")
        print("-" * 55)
    print()
    return ale_all