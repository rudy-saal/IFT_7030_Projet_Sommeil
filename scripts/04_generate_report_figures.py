"""Génère les figures ET les tableaux du rapport final (Jalon 4) à partir de
`results/comparison_table.csv`, la grille complète (5 modèles x 3 configs de
canaux x 3 jeux d'évaluation = 45 lignes).

Produit une version FRANÇAISE (`results/figures/fr/`) et une version ANGLAISE
(`results/figures/en/`), chacune avec :
  1. `fig1_*`: objectif n°1 du projet (comparaison de canaux) : macro-F1 sur
     SC-test, barres groupées par modèle x config de canaux.
  2. `fig2_*`: objectif n°2 (généralisation inter-population) : macro-F1 sur
     SC-test vs ST-placebo vs ST-temazépam, pour la config de canaux "eeg_eog"
     (la meilleure pour tous les modèles, voir figure 1).
  3. `fig3_*`: vue d'ensemble compacte des 45 lignes (carte de chaleur modèle
     x [canaux, jeu d'évaluation]), utile en annexe.
  4. `fig4_*`: analyse de sensibilité du trim de Wake (Jalon 4, Niveau 1,
     voir scripts/08_wake_trim_sensitivity.py) : macro-F1 sur SC-test pour
     3 durées de buffer de Wake (15/30/60 min), canal eeg_eog seulement,
     à partir de `results/wake_trim_sensitivity.csv`.
  5. `table1_*.md` / `table2_*.md` / `table3_*.md`: les mêmes histoires
     (canaux, généralisation, sensibilité du trim) en tableau Markdown, pour
     qui préfère/a besoin de valeurs exactes plutôt qu'une figure dans le
     rapport.
  6. `fig7_*`/`table6_*`: variance d'entraînement sur 5 seeds (voir les scripts scripts/14_multi_seed_grid.py et
     scripts/15_multi_seed_summary.py), moyenne ± écart-type du macro-F1,
     canal eeg_eog pour la figure, les 3 canaux pour le tableau complet.

Usage (depuis la racine du repo, avec le venv actif) :
    python scripts/04_generate_report_figures.py

Palette et conventions de couleur suivies depuis la skill "dataviz" (voir
references/palette.md) : les 3 premières teintes catégorielles de la palette de
référence (bleu/orange/aqua) sont les seules qui passent la validation
"all-pairs" (daltonisme + vision normale) pour 3 catégories affichées
simultanément, exactement notre cas (3 configs de canaux, puis 3 jeux
d'évaluation). La carte de chaleur utilise la rampe séquentielle bleue (une
seule teinte, du clair au foncé) plutôt qu'un arc-en-ciel.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Force stdout en UTF-8 sur Windows, voir scripts/preprocess.py pour la même correction
sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPARISON_TABLE_PATH = REPO_ROOT / "results" / "comparison_table.csv"
WAKE_SENSITIVITY_TABLE_PATH = REPO_ROOT / "results" / "wake_trim_sensitivity.csv"
SC_PLUS_ST_TABLE_PATH = REPO_ROOT / "results" / "sc_plus_st_experiment.csv"
DCSM_TABLE_PATH = REPO_ROOT / "results" / "dcsm_generalization.csv"
MULTI_SEED_SUMMARY_PATH = REPO_ROOT / "results" / "multi_seed_summary.csv"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

# Palette catégorielle (3 premières teintes de la palette de référence
# dataviz, les seules validées "all-pairs" pour 3 catégories simultanées).
CATEGORICAL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # bleu, orange, aqua

# Rampe séquentielle bleue (une seule teinte, clair -> foncé), utilisée pour la
# carte de chaleur (magnitude du macro-F1, pas une identité de catégorie).
SEQUENTIAL_BLUE_CMAP = "Blues"

# Encre/grille recommandées par la skill (mode clair), gris discrets plutôt
# que du noir pur pour les éléments secondaires, le texte porte l'information,
# jamais la couleur d'une série.
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRIDLINE = "#e1e0d9"

# "tinysleepnet" (Jalon 4) a été ajouté APRÈS les 5 premiers modèles,
# mais couvre exactement la même grille complète (3 canaux x 3 jeux
# d'évaluation, voir scripts/12_train_tinysleepnet.py), donc inclus directement
# dans MODEL_ORDER plutôt que traité à part comme sc_plus_st/DCSM (qui eux ne
# couvrent qu'une partie de la grille, canal eeg_eog seulement, pour les 5
# premiers modèles uniquement, voir fig5/fig6 plus bas).
MODEL_ORDER = ["classical_lr", "classical_rf", "xgboost", "cnn1d", "attnsleep", "tinysleepnet", "mamba"]
# Les 7 modèles du projet, tous couverts par l'analyse de sensibilité du trim
# de Wake (scripts/08_wake_trim_sensitivity.py) - tinysleepnet/mamba (ajoutés
# après la décision initiale de scope) ont été inclus par la suite, voir
# make_figure_4_wake_trim_sensitivity() plus bas
WAKE_TRIM_MODEL_ORDER = MODEL_ORDER
# Les 7 modèles du projet, tous couverts par l'entraînement combiné SC+ST
# (scripts/09_sc_plus_st_experiment.py) et la généralisation externe DCSM
# (scripts/11_evaluate_on_dcsm.py), voir fig5/fig6 plus bas.
SC_PLUS_ST_MODEL_ORDER = MODEL_ORDER
CHANNEL_ORDER = ["eeg_only", "eog_only", "eeg_eog"]
EVAL_ORDER = ["sc", "st_placebo", "st_temazepam"]
BUFFER_MIN_ORDER = [15, 30, 60]
TRAIN_SOURCE_ORDER = ["sc", "sc_plus_st"]

# Toutes les chaînes affichées, par langue, une seule source à modifier pour
# ajouter une 3e langue plus tard, plutôt que de dupliquer les fonctions de
# figure/tableau. "code" garde le nom de fichier stable peu importe la langue
# (ex. "fig1"), "label"/"title"/etc. sont ce qui s'affiche réellement.
LABELS = {
    "fr": {
        "model": {
            "classical_lr": "Régression\nlogistique",
            "classical_rf": "Random\nForest",
            "xgboost": "XGBoost",
            "cnn1d": "CNN1D",
            "attnsleep": "AttnSleep",
            "tinysleepnet": "TinySleepNet",
            "mamba": "Mamba",
        },
        "channel": {"eeg_only": "EEG seul", "eog_only": "EOG seul", "eeg_eog": "EEG+EOG"},
        "eval": {"sc": "SC-test", "st_placebo": "ST-placebo", "st_temazepam": "ST-temazépam"},
        "buffer_min": {15: "15 min", 30: "30 min (défaut)", 60: "60 min"},
        "train_source": {"sc": "SC seulement", "sc_plus_st": "SC+ST (11 sujets ajoutés)"},
        "macro_f1": "Macro-F1",
        "fig1_title": "Comparaison de canaux - Macro-F1 sur SC-test",
        "fig1_filename": "fig1_comparaison_canaux.png",
        "fig2_title": "Généralisation SC → ST - Macro-F1 (canaux : {channels})",
        "fig2_filename": "fig2_generalisation_sc_st.png",
        "fig3_title": "Grille complète du Jalon 4 - Macro-F1 (45 combinaisons)",
        "fig3_filename": "fig3_grille_complete.png",
        "fig4_title": "Sensibilité du trim de Wake - Macro-F1 sur SC-test (canaux : EEG+EOG)",
        "fig4_filename": "fig4_sensibilite_trim_wake.png",
        "fig5_title": "Entraînement combiné SC+ST - Macro-F1 moyen sur ST tenu à l'écart (canaux : EEG+EOG)",
        "fig5_filename": "fig5_entrainement_combine_sc_st.png",
        "fig6_title": "Généralisation externe - DCSM (macro-F1, canaux : EEG+EOG, 30 sujets)",
        "fig6_filename": "fig6_generalisation_dcsm.png",
        "table1_title": "Tableau 1 - Comparaison de canaux (macro-F1 sur SC-test)",
        "table1_filename": "table1_comparaison_canaux.md",
        "table2_title": "Tableau 2 - Généralisation SC → ST (macro-F1, canaux EEG+EOG)",
        "table2_filename": "table2_generalisation_sc_st.md",
        "table3_title": "Tableau 3 - Sensibilité du trim de Wake (macro-F1 sur SC-test, canaux EEG+EOG)",
        "table3_filename": "table3_sensibilite_trim_wake.md",
        "table4_title": "Tableau 4 - Entraînement combiné SC+ST, détail complet (macro-F1, canaux EEG+EOG)",
        "table4_filename": "table4_entrainement_combine_sc_st.md",
        "table4_cols": ["SC (SC)", "SC (SC+ST)", "Placebo (SC)", "Placebo (SC+ST)", "Temazépam (SC)", "Temazépam (SC+ST)"],
        "table5_title": "Tableau 5 - Généralisation externe DCSM (macro-F1, canaux EEG+EOG)",
        "table5_filename": "table5_generalisation_dcsm.md",
        "table_model_col": "Modèle",
        "fig7_title": "Variance d'entraînement sur 5 seeds - Moyenne ± écart-type du macro-F1 (canaux : EEG+EOG)",
        "fig7_filename": "fig7_variance_multi_seed.png",
        "table6_title": "Tableau 6 - Variance d'entraînement sur 5 seeds, détail complet (moyenne/écart-type du macro-F1, les 3 configs de canaux)",
        "table6_filename": "table6_variance_multi_seed.md",
        "table6_channel_col": "Canaux",
        "table6_eval_col": "Éval.",
        "table6_mean_col": "Moyenne",
        "table6_std_col": "Écart-type",
    },
    "en": {
        "model": {
            "classical_lr": "Logistic\nRegression",
            "classical_rf": "Random\nForest",
            "xgboost": "XGBoost",
            "cnn1d": "CNN1D",
            "attnsleep": "AttnSleep",
            "tinysleepnet": "TinySleepNet",
            "mamba": "Mamba",
        },
        "channel": {"eeg_only": "EEG only", "eog_only": "EOG only", "eeg_eog": "EEG+EOG"},
        "eval": {"sc": "SC-test", "st_placebo": "ST-placebo", "st_temazepam": "ST-temazepam"},
        "buffer_min": {15: "15 min", 30: "30 min (default)", 60: "60 min"},
        "train_source": {"sc": "SC only", "sc_plus_st": "SC+ST (11 subjects added)"},
        "macro_f1": "Macro-F1",
        "fig1_title": "Channel Comparison - Macro-F1 on SC-test",
        "fig1_filename": "fig1_channel_comparison.png",
        "fig2_title": "SC → ST Generalization - Macro-F1 (channels: {channels})",
        "fig2_filename": "fig2_generalization_sc_st.png",
        "fig3_title": "Full Jalon 4 Grid - Macro-F1 (45 combinations)",
        "fig3_filename": "fig3_full_grid.png",
        "fig4_title": "Wake-Trim Sensitivity - Macro-F1 on SC-test (channels: EEG+EOG)",
        "fig4_filename": "fig4_wake_trim_sensitivity.png",
        "fig5_title": "Combined SC+ST Training - Mean Macro-F1 on Held-Out ST (channels: EEG+EOG)",
        "fig5_filename": "fig5_combined_sc_st_training.png",
        "fig6_title": "External Generalization - DCSM (macro-F1, channels: EEG+EOG, 30 subjects)",
        "fig6_filename": "fig6_dcsm_generalization.png",
        "table1_title": "Table 1 - Channel Comparison (macro-F1 on SC-test)",
        "table1_filename": "table1_channel_comparison.md",
        "table2_title": "Table 2 - SC → ST Generalization (macro-F1, EEG+EOG channels)",
        "table2_filename": "table2_generalization_sc_st.md",
        "table3_title": "Table 3 - Wake-Trim Sensitivity (macro-F1 on SC-test, EEG+EOG channels)",
        "table3_filename": "table3_wake_trim_sensitivity.md",
        "table4_title": "Table 4 - Combined SC+ST Training, Full Breakdown (macro-F1, EEG+EOG channels)",
        "table4_filename": "table4_combined_sc_st_training.md",
        "table4_cols": ["SC (SC)", "SC (SC+ST)", "Placebo (SC)", "Placebo (SC+ST)", "Temazepam (SC)", "Temazepam (SC+ST)"],
        "table5_title": "Table 5 - External Generalization DCSM (macro-F1, EEG+EOG channels)",
        "table5_filename": "table5_dcsm_generalization.md",
        "table_model_col": "Model",
        "fig7_title": "Training Variance Across 5 Seeds - Mean ± Std of Macro-F1 (channels: EEG+EOG)",
        "fig7_filename": "fig7_multi_seed_variance.png",
        "table6_title": "Table 6 - Training Variance Across 5 Seeds, Full Breakdown (mean/std of macro-F1, all 3 channel configs)",
        "table6_filename": "table6_multi_seed_variance.md",
        "table6_channel_col": "Channels",
        "table6_eval_col": "Eval.",
        "table6_mean_col": "Mean",
        "table6_std_col": "Std",
    },
}


def load_table() -> pd.DataFrame:
    if not COMPARISON_TABLE_PATH.exists():
        raise FileNotFoundError(
            f"{COMPARISON_TABLE_PATH} introuvable - lancer scripts/run_all_experiments.sh d'abord."
        )
    return pd.read_csv(COMPARISON_TABLE_PATH)


def load_wake_sensitivity_table() -> pd.DataFrame:
    if not WAKE_SENSITIVITY_TABLE_PATH.exists():
        raise FileNotFoundError(
            f"{WAKE_SENSITIVITY_TABLE_PATH} introuvable - lancer scripts/08_wake_trim_sensitivity.py d'abord."
        )
    return pd.read_csv(WAKE_SENSITIVITY_TABLE_PATH)


def load_sc_plus_st_table() -> pd.DataFrame:
    if not SC_PLUS_ST_TABLE_PATH.exists():
        raise FileNotFoundError(
            f"{SC_PLUS_ST_TABLE_PATH} introuvable - lancer scripts/09_sc_plus_st_experiment.py d'abord."
        )
    return pd.read_csv(SC_PLUS_ST_TABLE_PATH)


def load_dcsm_table() -> pd.DataFrame:
    if not DCSM_TABLE_PATH.exists():
        raise FileNotFoundError(
            f"{DCSM_TABLE_PATH} introuvable - lancer scripts/10_fetch_dcsm_subset.py puis scripts/11_evaluate_on_dcsm.py d'abord."
        )
    return pd.read_csv(DCSM_TABLE_PATH)


def load_multi_seed_summary_table() -> pd.DataFrame:
    """
    Moyenne/écart-type du macro-F1 sur 5 points (le run officiel non-seedé +
    les 4 seeds additionnels 43/44/45/46, voir scripts/14_multi_seed_grid.py et
    scripts/15_multi_seed_summary.py qui produit ce CSV résumé)
    """
    if not MULTI_SEED_SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"{MULTI_SEED_SUMMARY_PATH} introuvable - lancer scripts/14_multi_seed_grid.py "
            "puis scripts/15_multi_seed_summary.py d'abord."
        )
    return pd.read_csv(MULTI_SEED_SUMMARY_PATH)


def _pivot_macro_f1(table: pd.DataFrame, group_col: str, group_order: list[str], bar_col: str, bar_order: list[str]) -> np.ndarray:
    """Retourne une matrice (len(group_order), len(bar_order)) de macro-F1,
    `np.nan` si une combinaison est absente de `table`. Partagée entre les
    figures à barres groupées et les tableaux Markdown équivalents, la même
    donnée doit produire exactement les mêmes chiffres dans les deux formats."""
    matrix = np.full((len(group_order), len(bar_order)), np.nan)
    for i, group_value in enumerate(group_order):
        for j, bar_value in enumerate(bar_order):
            row = table[(table[group_col] == group_value) & (table[bar_col] == bar_value)]
            if len(row):
                matrix[i, j] = row["macro_f1"].iloc[0]
    return matrix


def _grouped_bar_chart(
    ax: plt.Axes,
    matrix: np.ndarray,
    group_labels: list[str],
    bar_labels: list[str],
    y_label: str,
    title: str,
    err_matrix: np.ndarray | None = None,
) -> None:
    """Trace un graphique à barres groupées à partir d'une matrice déjà pivotée
    (group x bar), voir _pivot_macro_f1(). Factorisé puisque les figures 1 et
    2 ont exactement la même structure (juste les données/étiquettes changent).

    `err_matrix`: Meme forme que `matrix`, optionnel (défaut `None` -> aucun
    changement pour les figures existantes), ajoute une barre d'erreur
    (±1 écart-type) sur chaque barre, utilisé par
    make_figure_7_multi_seed_variance() pour visualiser la variance
    d'entraînement sur plusieurs seeds
    """
    n_groups, n_bars = matrix.shape
    bar_width = 0.8 / n_bars
    x_positions = np.arange(n_groups)

    for i in range(n_bars):
        heights = matrix[:, i]
        offset = (i - (n_bars - 1) / 2) * bar_width
        yerr = err_matrix[:, i] if err_matrix is not None else None
        bars = ax.bar(
            x_positions + offset,
            heights,
            width=bar_width * 0.92,  # léger espacement entre barres adjacentes (voir marks-and-anatomy.md)
            color=CATEGORICAL_COLORS[i],
            label=bar_labels[i],
            yerr=yerr,
            capsize=3 if yerr is not None else 0,
            ecolor=TEXT_SECONDARY,
        )
        # Étiquette directe au-dessus de chaque barre, peu de groupes (5 modèles
        # x 3 barres = 15 valeurs), donc les étiqueter toutes reste lisible et
        # utile pour un rapport (précision exacte visible sans deviner sur l'axe).
        for bar, height in zip(bars, heights):
            if not np.isnan(height):
                ax.annotate(
                    f"{height:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=TEXT_SECONDARY,
                )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(group_labels, color=TEXT_PRIMARY)
    ax.set_ylabel(y_label, color=TEXT_PRIMARY)
    ax.set_ylim(0, 1.0)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=12, fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=n_bars)
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRIDLINE)


def _write_markdown_table(matrix: np.ndarray, row_labels: list[str], col_labels: list[str], row_header: str, title: str, out_path: Path) -> None:
    """Écrit `matrix` (row_labels x col_labels) comme tableau Markdown, avec un
    titre en en-tête, format universel (rendu par GitHub, Pandoc, la plupart
    des éditeurs), pas besoin de dépendance supplémentaire (ex. LaTeX) pour
    l'instant, chacun convertit dans le format qu'il veut pour le rapport."""
    lines = [f"# {title}", ""]
    lines.append("| " + row_header + " | " + " | ".join(col_labels) + " |")
    lines.append("|" + "---|" * (len(col_labels) + 1))
    for row_label, row_values in zip(row_labels, matrix):
        formatted = [f"{v:.3f}" if not np.isnan(v) else "-" for v in row_values]
        lines.append("| " + row_label.replace("\n", " ") + " | " + " | ".join(formatted) + " |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  {out_path.name}")


def make_figure_1_channel_comparison(table: pd.DataFrame, lang: dict, out_dir: Path) -> None:
    """Objectif n°1 du projet : comparaison de canaux. Macro-F1 sur SC-test
    (eval_on="sc"), une config de canaux par barre, un groupe par modèle."""
    sc_test = table[table["eval_on"] == "sc"]
    matrix = _pivot_macro_f1(sc_test, "model", MODEL_ORDER, "channels", CHANNEL_ORDER)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    _grouped_bar_chart(
        ax,
        matrix,
        group_labels=[lang["model"][m] for m in MODEL_ORDER],
        bar_labels=[lang["channel"][c] for c in CHANNEL_ORDER],
        y_label=lang["macro_f1"],
        title=lang["fig1_title"],
    )
    fig.tight_layout()
    out_path = out_dir / lang["fig1_filename"]
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  {out_path.name}")

    _write_markdown_table(
        matrix,
        row_labels=[lang["model"][m] for m in MODEL_ORDER],
        col_labels=[lang["channel"][c] for c in CHANNEL_ORDER],
        row_header=lang["table_model_col"],
        title=lang["table1_title"],
        out_path=out_dir / lang["table1_filename"],
    )


def make_figure_2_generalization(table: pd.DataFrame, lang: dict, out_dir: Path, channels: str = "eeg_eog") -> None:
    """Objectif n°2 du projet : généralisation SC -> ST. Macro-F1 sur SC-test,
    ST-placebo et ST-temazépam, pour la config de canaux `channels` (eeg_eog
    par défaut, la meilleure pour tous les modèles, voir figure 1)."""
    subset = table[table["channels"] == channels]
    matrix = _pivot_macro_f1(subset, "model", MODEL_ORDER, "eval_on", EVAL_ORDER)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    _grouped_bar_chart(
        ax,
        matrix,
        group_labels=[lang["model"][m] for m in MODEL_ORDER],
        bar_labels=[lang["eval"][e] for e in EVAL_ORDER],
        y_label=lang["macro_f1"],
        title=lang["fig2_title"].format(channels=lang["channel"][channels]),
    )
    fig.tight_layout()
    out_path = out_dir / lang["fig2_filename"]
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  {out_path.name}")

    _write_markdown_table(
        matrix,
        row_labels=[lang["model"][m] for m in MODEL_ORDER],
        col_labels=[lang["eval"][e] for e in EVAL_ORDER],
        row_header=lang["table_model_col"],
        title=lang["table2_title"],
        out_path=out_dir / lang["table2_filename"],
    )


def make_figure_3_full_grid_heatmap(table: pd.DataFrame, lang: dict, out_dir: Path) -> None:
    """Vue d'ensemble compacte des 45 lignes : une carte de chaleur modèle x
    (config de canaux, jeu d'évaluation), couleur = macro-F1. Sert surtout de
    figure d'annexe, les figures 1 et 2 racontent déjà les 2 histoires
    principales (canaux, généralisation) séparément et plus clairement."""
    columns = [(ch, ev) for ch in CHANNEL_ORDER for ev in EVAL_ORDER]
    matrix = np.full((len(MODEL_ORDER), len(columns)), np.nan)

    for i, model in enumerate(MODEL_ORDER):
        for j, (channels, eval_on) in enumerate(columns):
            row = table[(table["model"] == model) & (table["channels"] == channels) & (table["eval_on"] == eval_on)]
            if len(row):
                matrix[i, j] = row["macro_f1"].iloc[0]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    im = ax.imshow(matrix, cmap=SEQUENTIAL_BLUE_CMAP, vmin=0.0, vmax=1.0, aspect="auto")

    # Étiquette directe dans chaque cellule, une carte de chaleur sans valeurs
    # affichées force le lecteur à deviner la magnitude exacte sur l'échelle de
    # couleur, ce qui est justement ce qu'on veut éviter pour un rapport.
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if not np.isnan(value):
                # Texte clair sur fond foncé, texte sombre sur fond clair (la
                # rampe séquentielle bleue devient foncée pour les valeurs hautes).
                text_color = "white" if value > 0.6 else TEXT_PRIMARY
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color=text_color)

    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels(
        [f"{lang['channel'][ch]}\n{lang['eval'][ev]}" for ch, ev in columns], fontsize=8, color=TEXT_PRIMARY
    )
    ax.set_yticks(range(len(MODEL_ORDER)))
    ax.set_yticklabels([lang["model"][m].replace("\n", " ") for m in MODEL_ORDER], color=TEXT_PRIMARY)
    ax.set_title(lang["fig3_title"], color=TEXT_PRIMARY, fontsize=12, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(lang["macro_f1"], color=TEXT_PRIMARY)

    # Séparateurs verticaux discrets entre les 3 groupes de config de canaux,
    # pour que la structure (3 blocs de 3 colonnes) soit visible d'un coup d'œil.
    for boundary in (2.5, 5.5):
        ax.axvline(boundary, color=GRIDLINE, linewidth=1.5)

    fig.tight_layout()
    out_path = out_dir / lang["fig3_filename"]
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  {out_path.name}")


def make_figure_4_wake_trim_sensitivity(wake_table: pd.DataFrame, lang: dict, out_dir: Path) -> None:
    """
    Jalon 4 (Wake Trim Analysis):
    Est-ce que WAKE_BUFFER_MIN = 30 (src/sleep_rem/config.py) est une décision robuste ou arbitraire?
    Macro-F1 sur SC-test, canal eeg_eog uniquement (seule config testée,
    voir scripts/08_wake_trim_sensitivity.py), pour 3 durées de buffer de Wake (15/30/60 min), un groupe par modèle.

    WAKE_TRIM_MODEL_ORDER (actuellement = MODEL_ORDER, les 7 modèles du projet,
    voir scripts/08_wake_trim_sensitivity.py, une constante séparée, par souci
    de clarté sur la provenance des données plutôt que par nécessité technique)
    """
    matrix = _pivot_macro_f1(wake_table, "model", WAKE_TRIM_MODEL_ORDER, "buffer_min", BUFFER_MIN_ORDER)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    _grouped_bar_chart(
        ax,
        matrix,
        group_labels=[lang["model"][m] for m in WAKE_TRIM_MODEL_ORDER],
        bar_labels=[lang["buffer_min"][b] for b in BUFFER_MIN_ORDER],
        y_label=lang["macro_f1"],
        title=lang["fig4_title"],
    )
    fig.tight_layout()
    out_path = out_dir / lang["fig4_filename"]
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  {out_path.name}")

    _write_markdown_table(
        matrix,
        row_labels=[lang["model"][m] for m in WAKE_TRIM_MODEL_ORDER],
        col_labels=[lang["buffer_min"][b] for b in BUFFER_MIN_ORDER],
        row_header=lang["table_model_col"],
        title=lang["table3_title"],
        out_path=out_dir / lang["table3_filename"],
    )


def _pivot_sc_plus_st_heldout_mean(table: pd.DataFrame) -> np.ndarray:
    """
    Moyenne macro-F1(ST-placebo tenu à l'écart, ST-temazépam tenu à l'écart)
    par (modèle, source d'entraînement), les 2 conditions montrent le même
    sens d'effet (voir résultats), les moyenner donne une seule barre lisible
    par source d'entraînement plutôt que de multiplier les barres par groupe.
    """
    matrix = np.full((len(SC_PLUS_ST_MODEL_ORDER), len(TRAIN_SOURCE_ORDER)), np.nan)
    for i, model in enumerate(SC_PLUS_ST_MODEL_ORDER):
        for j, train_on in enumerate(TRAIN_SOURCE_ORDER):
            rows = table[
                (table["model"] == model) & (table["train_on"] == train_on)
                & (table["eval_on"].isin(["st_placebo_heldout", "st_temazepam_heldout"]))
            ]
            if len(rows):
                matrix[i, j] = rows["macro_f1"].mean()
    return matrix


def _pivot_sc_plus_st_full(table: pd.DataFrame) -> np.ndarray:
    """
    Détail complet (6 colonnes: SC/placebo/temazépam, chacun avant et après
    l'ajout des 11 sujets ST à l'entraînement), voir table4_cols dans LABELS.
    """
    combos = [
        ("sc", "sc"), ("sc_plus_st", "sc"),
        ("sc", "st_placebo_heldout"), ("sc_plus_st", "st_placebo_heldout"),
        ("sc", "st_temazepam_heldout"), ("sc_plus_st", "st_temazepam_heldout"),
    ]
    matrix = np.full((len(SC_PLUS_ST_MODEL_ORDER), len(combos)), np.nan)
    for i, model in enumerate(SC_PLUS_ST_MODEL_ORDER):
        for j, (train_on, eval_on) in enumerate(combos):
            row = table[(table["model"] == model) & (table["train_on"] == train_on) & (table["eval_on"] == eval_on)]
            if len(row):
                matrix[i, j] = row["macro_f1"].iloc[0]
    return matrix


def make_figure_5_sc_plus_st(sc_plus_st_table: pd.DataFrame, lang: dict, out_dir: Path) -> None:
    """
    Jalon 4 (SC + ST):
    Est-ce qu'ajouter la moitié des sujets ST (11/22, voir scripts/09_sc_plus_st_experiment.py)
    à l'entraînement, en plus de SC, change la généralisation sur les 11 sujets ST RESTANTS
    (tenus à l'écart, jamais vus à l'entraînement)?
    Comparaison équitable: Memes 11 sujets évalués dans les deux cas (SC seul vs SC+ST).
    """
    matrix = _pivot_sc_plus_st_heldout_mean(sc_plus_st_table)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    _grouped_bar_chart(
        ax,
        matrix,
        group_labels=[lang["model"][m] for m in SC_PLUS_ST_MODEL_ORDER],
        bar_labels=[lang["train_source"][t] for t in TRAIN_SOURCE_ORDER],
        y_label=lang["macro_f1"],
        title=lang["fig5_title"],
    )
    fig.tight_layout()
    out_path = out_dir / lang["fig5_filename"]
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  {out_path.name}")

    full_matrix = _pivot_sc_plus_st_full(sc_plus_st_table)
    _write_markdown_table(
        full_matrix,
        row_labels=[lang["model"][m] for m in SC_PLUS_ST_MODEL_ORDER],
        col_labels=lang["table4_cols"],
        row_header=lang["table_model_col"],
        title=lang["table4_title"],
        out_path=out_dir / lang["table4_filename"],
    )


def make_figure_6_dcsm(dcsm_table: pd.DataFrame, lang: dict, out_dir: Path) -> None:
    """
    Jalon 4 (DCSM): Généralisation à DCSM, un dataset EXTERNE à
    Sleep-EDF (centre clinique différent, population clinique diverse plutôt
    que des sujets sains, voir src/sleep_rem/data/dcsm_loader.py).
    Une seule barre par modèle (une seule "catégorie", le macro-F1 sur DCSM, pas besoin
    de la palette catégorielle à 3 teintes ici).
    """
    models_present = [m for m in SC_PLUS_ST_MODEL_ORDER if m in dcsm_table["model"].values]
    matrix = np.full((len(models_present), 1), np.nan)
    for i, model in enumerate(models_present):
        row = dcsm_table[dcsm_table["model"] == model]
        if len(row):
            matrix[i, 0] = row["macro_f1"].iloc[0]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    _grouped_bar_chart(
        ax,
        matrix,
        group_labels=[lang["model"][m] for m in models_present],
        bar_labels=["DCSM"],
        y_label=lang["macro_f1"],
        title=lang["fig6_title"],
    )
    ax.get_legend().set_visible(False)  # une seule série, le titre suffit
    fig.tight_layout()
    out_path = out_dir / lang["fig6_filename"]
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  {out_path.name}")

    _write_markdown_table(
        matrix,
        row_labels=[lang["model"][m] for m in models_present],
        col_labels=["DCSM"],
        row_header=lang["table_model_col"],
        title=lang["table5_title"],
        out_path=out_dir / lang["table5_filename"],
    )


def make_figure_7_multi_seed_variance(multi_seed_table: pd.DataFrame, lang: dict, out_dir: Path) -> None:
    """
    Quantifie la variance d'entraînement
    (moyenne ± écart-type du macro-F1 sur 5 points de mesure, le run officiel
    non-seedé + 4 seeds additionnels, voir scripts/14_multi_seed_grid.py et
    scripts/15_multi_seed_summary.py) pour les 7 modèles, canal eeg_eog
    (le canal vedette des sections 4/5/8/9), sur les 3 jeux d'évaluation.
    """
    subset = multi_seed_table[multi_seed_table["channels"] == "eeg_eog"]
    mean_matrix = np.full((len(MODEL_ORDER), len(EVAL_ORDER)), np.nan)
    std_matrix = np.full((len(MODEL_ORDER), len(EVAL_ORDER)), np.nan)
    for i, model in enumerate(MODEL_ORDER):
        for j, eval_on in enumerate(EVAL_ORDER):
            row = subset[(subset["model"] == model) & (subset["eval_on"] == eval_on)]
            if len(row):
                mean_matrix[i, j] = row["mean_macro_f1"].iloc[0]
                std_matrix[i, j] = row["std_macro_f1"].iloc[0]

    fig, ax = plt.subplots(figsize=(11, 6))
    _grouped_bar_chart(
        ax,
        mean_matrix,
        group_labels=[lang["model"][m] for m in MODEL_ORDER],
        bar_labels=[lang["eval"][e] for e in EVAL_ORDER],
        y_label=lang["macro_f1"],
        title=lang["fig7_title"],
        err_matrix=std_matrix,
    )
    fig.tight_layout()
    out_path = out_dir / lang["fig7_filename"]
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  {out_path.name}")

    # Tableau complet (les 3 configs de canaux, pas seulement eeg_eog) pour
    # qui a besoin des chiffres exacts des 63 combinaisons, pas juste la figure.
    # Écrit à la main (pas de dépendance à `tabulate`/DataFrame.to_markdown(),
    # voir _write_markdown_table() pour le même choix ailleurs dans ce script).
    headers = [lang["table_model_col"], lang["table6_channel_col"], lang["table6_eval_col"], lang["table6_mean_col"], lang["table6_std_col"]]
    lines = [f"# {lang['table6_title']}", "", f"| {' | '.join(headers)} |", f"|{'---|' * len(headers)}"]
    for _, row in multi_seed_table.iterrows():
        model_label = lang["model"][row["model"]].replace("\n", " ")
        channel_label = lang["channel"][row["channels"]]
        eval_label = lang["eval"][row["eval_on"]]
        lines.append(f"| {model_label} | {channel_label} | {eval_label} | {row['mean_macro_f1']:.3f} | {row['std_macro_f1']:.3f} |")

    out_table_path = out_dir / lang["table6_filename"]
    with open(out_table_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  {out_table_path.name}")


def main() -> None:
    table = load_table()
    wake_table = load_wake_sensitivity_table()
    sc_plus_st_table = load_sc_plus_st_table()
    dcsm_table = load_dcsm_table()
    multi_seed_table = load_multi_seed_summary_table()

    expected_rows = len(MODEL_ORDER) * len(CHANNEL_ORDER) * len(EVAL_ORDER)
    if len(table) != expected_rows:
        print(
            f"ATTENTION : {len(table)} lignes dans comparison_table.csv, {expected_rows} attendues "
            f"({len(MODEL_ORDER)} modèles x {len(CHANNEL_ORDER)} canaux x {len(EVAL_ORDER)} jeux d'évaluation) - "
            "les figures pourraient avoir des cases vides."
        )

    expected_wake_rows = len(WAKE_TRIM_MODEL_ORDER) * len(BUFFER_MIN_ORDER)
    if len(wake_table) != expected_wake_rows:
        print(
            f"ATTENTION : {len(wake_table)} lignes dans wake_trim_sensitivity.csv, {expected_wake_rows} attendues "
            f"({len(WAKE_TRIM_MODEL_ORDER)} modèles x {len(BUFFER_MIN_ORDER)} durées de buffer) - "
            "la figure 4 pourrait avoir des cases vides."
        )

    expected_sc_plus_st_rows = len(SC_PLUS_ST_MODEL_ORDER) * len(TRAIN_SOURCE_ORDER) * 3
    if len(sc_plus_st_table) != expected_sc_plus_st_rows:
        print(
            f"ATTENTION : {len(sc_plus_st_table)} lignes dans sc_plus_st_experiment.csv, {expected_sc_plus_st_rows} attendues - "
            "la figure 5 pourrait avoir des cases vides."
        )

    for lang_code, lang in LABELS.items():
        out_dir = FIGURES_DIR / lang_code
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{lang_code}]")
        make_figure_1_channel_comparison(table, lang, out_dir)
        make_figure_2_generalization(table, lang, out_dir)
        make_figure_3_full_grid_heatmap(table, lang, out_dir)
        make_figure_4_wake_trim_sensitivity(wake_table, lang, out_dir)
        make_figure_5_sc_plus_st(sc_plus_st_table, lang, out_dir)
        make_figure_6_dcsm(dcsm_table, lang, out_dir)
        make_figure_7_multi_seed_variance(multi_seed_table, lang, out_dir)


if __name__ == "__main__":
    main()
