# Tableau 6 - Variance d'entraînement sur 5 seeds, détail complet (moyenne/écart-type du macro-F1, les 3 configs de canaux)

| Modèle | Canaux | Éval. | Moyenne | Écart-type |
|---|---|---|---|---|
| Régression logistique | EEG seul | SC-test | 0.615 | 0.000 |
| Régression logistique | EEG seul | ST-placebo | 0.730 | 0.000 |
| Régression logistique | EEG seul | ST-temazépam | 0.753 | 0.000 |
| Régression logistique | EOG seul | SC-test | 0.619 | 0.000 |
| Régression logistique | EOG seul | ST-placebo | 0.404 | 0.000 |
| Régression logistique | EOG seul | ST-temazépam | 0.508 | 0.000 |
| Régression logistique | EEG+EOG | SC-test | 0.677 | 0.000 |
| Régression logistique | EEG+EOG | ST-placebo | 0.652 | 0.000 |
| Régression logistique | EEG+EOG | ST-temazépam | 0.714 | 0.000 |
| Random Forest | EEG seul | SC-test | 0.688 | 0.003 |
| Random Forest | EEG seul | ST-placebo | 0.480 | 0.004 |
| Random Forest | EEG seul | ST-temazépam | 0.476 | 0.003 |
| Random Forest | EOG seul | SC-test | 0.738 | 0.001 |
| Random Forest | EOG seul | ST-placebo | 0.539 | 0.002 |
| Random Forest | EOG seul | ST-temazépam | 0.511 | 0.002 |
| Random Forest | EEG+EOG | SC-test | 0.775 | 0.002 |
| Random Forest | EEG+EOG | ST-placebo | 0.513 | 0.002 |
| Random Forest | EEG+EOG | ST-temazépam | 0.500 | 0.003 |
| XGBoost | EEG seul | SC-test | 0.773 | 0.000 |
| XGBoost | EEG seul | ST-placebo | 0.789 | 0.000 |
| XGBoost | EEG seul | ST-temazépam | 0.807 | 0.000 |
| XGBoost | EOG seul | SC-test | 0.730 | 0.000 |
| XGBoost | EOG seul | ST-placebo | 0.624 | 0.000 |
| XGBoost | EOG seul | ST-temazépam | 0.587 | 0.000 |
| XGBoost | EEG+EOG | SC-test | 0.807 | 0.000 |
| XGBoost | EEG+EOG | ST-placebo | 0.765 | 0.000 |
| XGBoost | EEG+EOG | ST-temazépam | 0.742 | 0.000 |
| CNN1D | EEG seul | SC-test | 0.833 | 0.006 |
| CNN1D | EEG seul | ST-placebo | 0.674 | 0.023 |
| CNN1D | EEG seul | ST-temazépam | 0.693 | 0.025 |
| CNN1D | EOG seul | SC-test | 0.805 | 0.014 |
| CNN1D | EOG seul | ST-placebo | 0.634 | 0.025 |
| CNN1D | EOG seul | ST-temazépam | 0.641 | 0.026 |
| CNN1D | EEG+EOG | SC-test | 0.853 | 0.004 |
| CNN1D | EEG+EOG | ST-placebo | 0.611 | 0.039 |
| CNN1D | EEG+EOG | ST-temazépam | 0.617 | 0.036 |
| AttnSleep | EEG seul | SC-test | 0.822 | 0.009 |
| AttnSleep | EEG seul | ST-placebo | 0.782 | 0.009 |
| AttnSleep | EEG seul | ST-temazépam | 0.804 | 0.008 |
| AttnSleep | EOG seul | SC-test | 0.824 | 0.008 |
| AttnSleep | EOG seul | ST-placebo | 0.764 | 0.039 |
| AttnSleep | EOG seul | ST-temazépam | 0.761 | 0.040 |
| AttnSleep | EEG+EOG | SC-test | 0.833 | 0.024 |
| AttnSleep | EEG+EOG | ST-placebo | 0.784 | 0.039 |
| AttnSleep | EEG+EOG | ST-temazépam | 0.786 | 0.031 |
| TinySleepNet | EEG seul | SC-test | 0.837 | 0.027 |
| TinySleepNet | EEG seul | ST-placebo | 0.758 | 0.064 |
| TinySleepNet | EEG seul | ST-temazépam | 0.771 | 0.061 |
| TinySleepNet | EOG seul | SC-test | 0.885 | 0.014 |
| TinySleepNet | EOG seul | ST-placebo | 0.628 | 0.145 |
| TinySleepNet | EOG seul | ST-temazépam | 0.640 | 0.142 |
| TinySleepNet | EEG+EOG | SC-test | 0.888 | 0.020 |
| TinySleepNet | EEG+EOG | ST-placebo | 0.774 | 0.091 |
| TinySleepNet | EEG+EOG | ST-temazépam | 0.754 | 0.078 |
| Mamba | EEG seul | SC-test | 0.880 | 0.008 |
| Mamba | EEG seul | ST-placebo | 0.617 | 0.086 |
| Mamba | EEG seul | ST-temazépam | 0.695 | 0.060 |
| Mamba | EOG seul | SC-test | 0.873 | 0.022 |
| Mamba | EOG seul | ST-placebo | 0.559 | 0.049 |
| Mamba | EOG seul | ST-temazépam | 0.666 | 0.052 |
| Mamba | EEG+EOG | SC-test | 0.884 | 0.013 |
| Mamba | EEG+EOG | ST-placebo | 0.658 | 0.102 |
| Mamba | EEG+EOG | ST-temazépam | 0.738 | 0.046 |
