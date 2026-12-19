"""
ale_visualize.py
----------------
Modul visualisasi untuk penelitian ALE (format publikasi IEEE, 300 DPI).

Semua fungsi di sini hanya membuat dan menyimpan grafik —
tidak ada komputasi model atau algoritma di sini.
"""

import os
import tempfile

os.environ.setdefault(
    'MPLCONFIGDIR',
    os.path.join(tempfile.gettempdir(), 'mpl_config'),
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =========================================================
# A. PERBANDINGAN KINERJA MODEL (RMSE & R²)
# =========================================================

def plot_model_comparison(eval_df: pd.DataFrame,
                          out_dir: str,
                          filename: str = 'model_comparison.png') -> str:
    """
    Membuat grafik perbandingan kinerja seluruh model (RMSE & R²)
    secara berdampingan.

    Panel kiri : RMSE pada data uji (semakin rendah semakin baik)
    Panel kanan: R² pada data uji dengan garis acuan baseline R² = 0

    Parameter
    ---------
    eval_df  : DataFrame hasil train_and_evaluate()
               kolom: 'Model', 'RMSE', 'R²'
    out_dir  : str direktori penyimpanan file gambar
    filename : str nama file output (default 'model_comparison.png')

    Kembalikan
    ----------
    out_path : str path lengkap file yang disimpan
    """
    df_plot = eval_df.sort_values(by='RMSE', ascending=True).reset_index(drop=True)
    models  = df_plot['Model'].tolist()
    rmses   = df_plot['RMSE'].values
    r2s     = df_plot['R²'].values

    # Sorot model terbaik (indeks 0) dengan warna hijau
    colors_rmse = ['#2ca02c' if i == 0 else '#1f77b4' for i in range(len(models))]
    colors_r2   = ['#2ca02c' if v > 0 else '#d62728' for v in r2s]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)

    # -- Panel 1: RMSE --
    bars1 = axes[0].bar(models, rmses, color=colors_rmse,
                        edgecolor='black', alpha=0.85, width=0.55)
    axes[0].set_title("Perbandingan RMSE Data Uji\n(Lebih Rendah Lebih Baik)",
                      fontsize=10, fontweight='bold')
    axes[0].set_ylabel("RMSE", fontsize=9, fontweight='bold')
    axes[0].set_ylim(0, max(rmses) * 1.18)
    axes[0].grid(axis='y', linestyle=':', alpha=0.6)
    axes[0].tick_params(axis='x', rotation=15, labelsize=8.5)

    for bar, val in zip(bars1, rmses):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + max(rmses) * 0.02,
            f"{val:.4f}",
            ha='center', va='bottom', fontsize=8.5, fontweight='bold',
        )

    # -- Panel 2: R² --
    bars2 = axes[1].bar(models, r2s, color=colors_r2,
                        edgecolor='black', alpha=0.85, width=0.55)
    axes[1].axhline(0, color='black', linestyle='--', linewidth=1.1,
                    label='Baseline ($R^2 = 0$)')
    axes[1].set_title(r"Perbandingan $R^2$ Data Uji" + "\n(Lebih Tinggi Lebih Baik)",
                      fontsize=10, fontweight='bold')
    axes[1].set_ylabel(r"$R^2$", fontsize=9, fontweight='bold')

    y_min = min(min(r2s) - 0.04, -0.05)
    y_max = max(max(r2s) + 0.04, 0.08)
    axes[1].set_ylim(y_min, y_max)
    axes[1].grid(axis='y', linestyle=':', alpha=0.6)
    axes[1].tick_params(axis='x', rotation=15, labelsize=8.5)
    axes[1].legend(fontsize=8, loc='lower right')

    offset = (y_max - y_min) * 0.03
    for bar, val in zip(bars2, r2s):
        y_pos = val + offset if val >= 0 else val - offset
        va    = 'bottom' if val >= 0 else 'top'
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{val:+.4f}",
            ha='center', va=va, fontsize=8.5, fontweight='bold',
        )

    plt.tight_layout()
    out_path = os.path.join(out_dir, filename)
    plt.savefig(out_path)
    plt.close()
    print(f"Grafik Perbandingan Model disimpan: {out_path}")
    return out_path


# =========================================================
# B. KURVA ALE 1 DIMENSI (Grid 2×2)
# =========================================================

def plot_ale_curves(ale_all: dict,
                    X_train: pd.DataFrame,
                    out_dir: str,
                    model_name: str = 'Random Forest',
                    feature_titles: dict = None,
                    filename: str = 'ale_curves.png') -> str:
    """
    Membuat dan menyimpan grid 2×2 kurva ALE untuk empat fitur kunci.

    Setiap subplot berisi:
    - Garis kurva ALE dengan titik per skala
    - Garis acuan netral y = 0
    - Rug plot distribusi responden
    """
    if feature_titles is None:
        feature_titles = {
            'social_media_sleep' : 'Dampak Medsos pd Jam Tidur',
            'focus_quality'      : 'Kualitas Konsentrasi / Fokus',
            'compare_with_others': 'Membandingkan Diri dg Orang Lain',
            'sad_content_feed'   : 'Paparan Feed Konten Sedih',
        }

    key_features = list(ale_all.keys())
    fig, axes    = plt.subplots(2, 2, figsize=(10, 8), dpi=300)
    axes         = axes.flatten()

    for idx, feat in enumerate(key_features):
        if idx >= len(axes):
            break
        ax       = axes[idx]
        ale_dict = ale_all[feat]
        x_vals   = list(ale_dict.keys())
        y_vals   = list(ale_dict.values())

        # Kurva ALE
        ax.plot(x_vals, y_vals, marker='o', color='#1f77b4',
                linewidth=2, markersize=6)
        # Garis acuan netral
        ax.axhline(0, color='gray', linestyle='--',
                   linewidth=1, alpha=0.7)
        # Rug plot (distribusi sampel)
        rug = X_train[feat]
        ax.plot(rug, np.full_like(rug, min(y_vals) - 0.05, dtype=float),
                '|', color='black', alpha=0.3, markersize=8)

        title = feature_titles.get(feat, feat)
        ax.set_title(f"{feat}\n({title})",
                     fontsize=10, fontweight='bold')
        ax.set_xlabel("Skala Likert (1 – 5)", fontsize=9)
        ax.set_ylabel("Efek ALE thdp Mood Disorder", fontsize=9)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.grid(True, linestyle=':', alpha=0.6)

    fig.suptitle(
        f"Kurva Accumulated Local Effects (ALE) 1D — Model {model_name}",
        fontsize=12, fontweight='bold', y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = os.path.join(out_dir, filename)
    plt.savefig(out_path)
    plt.close()
    print(f"Grafik kurva ALE disimpan         : {out_path}")
    return out_path


# =========================================================
# C. FEATURE IMPORTANCE GLOBAL (Horizontal Bar Chart)
# =========================================================

def plot_feature_importance(fi_df: pd.DataFrame,
                            out_dir: str,
                            model_name: str = 'Random Forest',
                            top_n: int = 10,
                            filename: str = 'feature_importance.png') -> str:
    """
    Membuat dan menyimpan bar chart horizontal Feature Importance.

    Otomatis menyesuaikan label sumbu dan judul berdasarkan model pemenang
    (Gini Importance untuk RF/GB, PredictionValuesChange untuk CatBoost).
    """
    # Kompatibel dengan kolom 'Importance' (baru) maupun 'Gini Importance' (lama)
    imp_col = 'Importance' if 'Importance' in fi_df.columns else 'Gini Importance'

    name_lower = model_name.lower()
    if 'catboost' in name_lower:
        xlabel = "Feature Importance — PredictionValuesChange (%)"
    elif 'ridge' in name_lower:
        xlabel = "Koefisien Absolut Ternormalisasi (%)"
    else:
        xlabel = "Gini Importance (%)"

    top = (
        fi_df.head(top_n)
        .sort_values(by=imp_col, ascending=True)
    )

    plt.figure(figsize=(8.5, 5), dpi=300)
    bars = plt.barh(
        top['Fitur'],
        top[imp_col] * 100,
        color='#2ca02c',
        edgecolor='black',
        alpha=0.85,
    )
    plt.xlabel(xlabel, fontsize=10, fontweight='bold')
    plt.title(f"Top {top_n} Fitur Terpenting ({model_name})",
              fontsize=11, fontweight='bold')
    plt.grid(axis='x', linestyle=':', alpha=0.6)

    max_w = (top[imp_col].max() * 100) if len(top) > 0 else 1.0
    plt.xlim(0, max_w * 1.18)

    for bar in bars:
        w = bar.get_width()
        plt.text(
            w + max_w * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}%",
            va='center', ha='left', fontsize=8,
        )

    plt.tight_layout()
    out_path = os.path.join(out_dir, filename)
    plt.savefig(out_path)
    plt.close()
    print(f"Grafik Feature Importance disimpan: {out_path}")
    return out_path


# =========================================================
# D. PREDIKSI vs AKTUAL (Scatter Plot)
# =========================================================

def plot_pred_vs_actual(model, X_test: pd.DataFrame,
                        y_test: pd.Series,
                        out_dir: str,
                        model_name: str = 'Random Forest',
                        filename: str = 'pred_vs_actual.png') -> str:
    """
    Membuat scatter plot prediksi (ŷ) vs nilai aktual (y).
    """
    y_pred = np.asarray(model.predict(X_test), dtype=float).ravel()

    plt.figure(figsize=(5, 5), dpi=300)
    plt.scatter(
        y_test, y_pred,
        alpha=0.6, color='#1f77b4',
        edgecolors='white', linewidth=0.4,
        s=40, label='Observasi',
    )
    plt.plot([1, 5], [1, 5], 'r--',
             linewidth=1.2, label='Prediksi Sempurna')
    plt.xlabel("Nilai Aktual $y$", fontsize=10)
    plt.ylabel(r"Nilai Prediksi $\hat{y}$", fontsize=10)
    plt.title(f"Prediksi vs Aktual ({model_name})",
              fontsize=11, fontweight='bold')
    plt.xlim(0.5, 5.5)
    plt.ylim(0.5, 5.5)
    plt.xticks([1, 2, 3, 4, 5])
    plt.yticks([1, 2, 3, 4, 5])
    plt.legend(fontsize=8)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()

    out_path = os.path.join(out_dir, filename)
    plt.savefig(out_path)
    plt.close()
    print(f"Grafik Prediksi vs Aktual disimpan: {out_path}")
    return out_path


# =========================================================
# E. DISTRIBUSI RESIDUAL (Histogram)
# =========================================================

def plot_residuals(model, X_test: pd.DataFrame,
                   y_test: pd.Series,
                   out_dir: str,
                   model_name: str = 'Random Forest',
                   filename: str = 'residual_distribution.png') -> str:
    """
    Membuat histogram distribusi residual (y - ŷ).
    """
    y_pred    = np.asarray(model.predict(X_test), dtype=float).ravel()
    residuals = y_test.values - y_pred
    mean_res  = float(residuals.mean())

    plt.figure(figsize=(6, 4), dpi=300)
    plt.hist(
        residuals, bins=20,
        color='#ff7f0e', edgecolor='black', alpha=0.8,
    )
    plt.axvline(0, color='red', linestyle='--', linewidth=1.2,
                label='Residual = 0')
    plt.axvline(mean_res, color='blue', linestyle=':', linewidth=1.2,
                label=f'Mean residual = {mean_res:.3f}')
    plt.xlabel(r"Residual ($y - \hat{y}$)", fontsize=10)
    plt.ylabel("Frekuensi", fontsize=10)
    plt.title(f"Distribusi Residual ({model_name})",
              fontsize=11, fontweight='bold')
    plt.legend(fontsize=8)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()

    out_path = os.path.join(out_dir, filename)
    plt.savefig(out_path)
    plt.close()
    print(f"Grafik Distribusi Residual disimpan: {out_path}")
    return out_path