# Tableau 4 - Entraînement combiné SC+ST, détail complet (macro-F1, canaux EEG+EOG)

| Modèle | SC (SC) | SC (SC+ST) | Placebo (SC) | Placebo (SC+ST) | Temazépam (SC) | Temazépam (SC+ST) |
|---|---|---|---|---|---|---|
| Régression logistique | 0.677 | 0.687 | 0.627 | 0.706 | 0.700 | 0.776 |
| Random Forest | 0.776 | 0.776 | 0.521 | 0.855 | 0.507 | 0.831 |
| XGBoost | 0.807 | 0.814 | 0.785 | 0.849 | 0.747 | 0.854 |
| CNN1D | 0.853 | 0.839 | 0.591 | 0.856 | 0.618 | 0.875 |
| AttnSleep | 0.846 | 0.842 | 0.734 | 0.889 | 0.751 | 0.878 |
| TinySleepNet | 0.901 | 0.914 | 0.743 | 0.890 | 0.769 | 0.899 |
| Mamba | 0.864 | 0.887 | 0.658 | 0.890 | 0.718 | 0.882 |
