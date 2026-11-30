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
  4. `table1_*.md` / `table2_*.md`: les mêmes 2 histoires (canaux,
     généralisation) en tableau Markdown, pour qui préfère/a besoin de valeurs
     exactes plutôt qu'une figure dans le rapport.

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
FIGURES_DIR = REPO_ROOT / "results" / "figures"

# Palette catégorielle (3 premières teintes de la palette de référence
# dataviz - les seules validées "all-pairs" pour 3 catégories simultanées).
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

MODEL_ORDER = ["classical_lr", "classical_rf", "xgboost", "cnn1d", "attnsleep"]
CHANNEL_ORDER = ["eeg_only", "eog_only", "eeg_eog"]
EVAL_ORDER = ["sc", "st_placebo", "st_temazepam"]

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
        },
        "channel": {"eeg_only": "EEG seul", "eog_only": "EOG seul", "eeg_eog": "EEG+EOG"},
        "eval": {"sc": "SC-test", "st_placebo": "ST-placebo", "st_temazepam": "ST-temazépam"},
        "macro_f1": "Macro-F1",
        "fig1_title": "Comparaison de canaux - Macro-F1 sur SC-test",
        "fig1_filename": "fig1_comparaison_canaux.png",
        "fig2_title": "Généralisation SC → ST - Macro-F1 (canaux : {channels})",
        "fig2_filename": "fig2_generalisation_sc_st.png",
        "fig3_title": "Grille complète du Jalon 4 - Macro-F1 (45 combinaisons)",
        "fig3_filename": "fig3_grille_complete.png",
        "table1_title": "Tableau 1 - Comparaison de canaux (macro-F1 sur SC-test)",
        "table1_filename": "table1_comparaison_canaux.md",
        "table2_title": "Tableau 2 - Généralisation SC → ST (macro-F1, canaux EEG+EOG)",
        "table2_filename": "table2_generalisation_sc_st.md",
        "table_model_col": "Modèle",
    },
    "en": {
        "model": {
            "classical_lr": "Logistic\nRegression",
            "classical_rf": "Random\nForest",
            "xgboost": "XGBoost",
            "cnn1d": "CNN1D",
            "attnsleep": "AttnSleep",
        },
        "channel": {"eeg_only": "EEG only", "eog_only": "EOG only", "eeg_eog": "EEG+EOG"},
        "eval": {"sc": "SC-test", "st_placebo": "ST-placebo", "st_temazepam": "ST-temazepam"},
        "macro_f1": "Macro-F1",
        "fig1_title": "Channel Comparison - Macro-F1 on SC-test",
        "fig1_filename": "fig1_channel_comparison.png",
        "fig2_title": "SC → ST Generalization - Macro-F1 (channels: {channels})",
        "fig2_filename": "fig2_generalization_sc_st.png",
        "fig3_title": "Full Jalon 4 Grid - Macro-F1 (45 combinations)",
        "fig3_filename": "fig3_full_grid.png",
        "table1_title": "Table 1 - Channel Comparison (macro-F1 on SC-test)",
        "table1_filename": "table1_channel_comparison.md",
        "table2_title": "Table 2 - SC → ST Generalization (macro-F1, EEG+EOG channels)",
        "table2_filename": "table2_generalization_sc_st.md",
        "table_model_col": "Model",
    },
}


def load_table() -> pd.DataFrame:
    if not COMPARISON_TABLE_PATH.exists():
        raise FileNotFoundError(
            f"{COMPARISON_TABLE_PATH} introuvable - lancer scripts/run_all_experiments.sh d'abord."
        )
    return pd.read_csv(COMPARISON_TABLE_PATH)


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
) -> None:
    """Trace un graphique à barres groupées à partir d'une matrice déjà pivotée
    (group x bar), voir _pivot_macro_f1(). Factorisé puisque les figures 1 et
    2 ont exactement la même structure (juste les données/étiquettes changent)."""
    n_groups, n_bars = matrix.shape
    bar_width = 0.8 / n_bars
    x_positions = np.arange(n_groups)

    for i in range(n_bars):
        heights = matrix[:, i]
        offset = (i - (n_bars - 1) / 2) * bar_width
        bars = ax.bar(
            x_positions + offset,
            heights,
            width=bar_width * 0.92,  # léger espacement entre barres adjacentes (voir marks-and-anatomy.md)
            color=CATEGORICAL_COLORS[i],
            label=bar_labels[i],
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


def main() -> None:
    table = load_table()

    expected_rows = len(MODEL_ORDER) * len(CHANNEL_ORDER) * len(EVAL_ORDER)
    if len(table) != expected_rows:
        print(
            f"ATTENTION : {len(table)} lignes dans comparison_table.csv, {expected_rows} attendues "
            f"({len(MODEL_ORDER)} modèles x {len(CHANNEL_ORDER)} canaux x {len(EVAL_ORDER)} jeux d'évaluation) - "
            "les figures pourraient avoir des cases vides."
        )

    for lang_code, lang in LABELS.items():
        out_dir = FIGURES_DIR / lang_code
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{lang_code}]")
        make_figure_1_channel_comparison(table, lang, out_dir)
        make_figure_2_generalization(table, lang, out_dir)
        make_figure_3_full_grid_heatmap(table, lang, out_dir)


if __name__ == "__main__":
    main()
