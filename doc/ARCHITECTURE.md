# IFT-7030 — Contexte de projet pour implémentation (à lire en premier)

Ce fichier résume tout le contexte accumulé en phase de proposition (recherche, feedback des TAs, choix d'architecture) pour que l'implémentation puisse démarrer directement, sans redécouvrir ce qui a déjà été décidé. Équipe : Mathieu-Jacques Daneault, Louis Barbonet, Rudy.

---

## 1. Objectif du projet

**Titre :** REM vs. Non-REM Sleep Detection: Channel Comparison and Cross-Population Generalization on Sleep-EDF Expanded

Deux objectifs principaux, tous deux pleinement supportés par les annotations de Sleep-EDF Expanded (pas besoin de pseudo-labels pour ceux-ci) :

1. **Comparaison de canaux** : comparer trois configurations d'entrée — **EEG seul** (Fpz-Cz, Pz-Oz), **EOG seul** (horizontal), **EEG+EOG combiné** — pour quantifier la contribution de chaque signal à la détection REM. Étend la comparaison de Kempfner et al. (2011), mais à bien plus grande échelle (153 nuits vs. leurs 20 sujets).
2. **Généralisation inter-population** : évaluer comment un modèle entraîné sur des enregistrements sains et sans médicament (Sleep Cassette, SC) généralise — sans réentraînement — à des enregistrements de sujets ayant reçu un sédatif (Sleep Telemetry, ST).

**Extension optionnelle (si le temps le permet) :** sous-classification phasique/tonique du sommeil REM. Pas de ground truth existant dans Sleep-EDF — nécessiterait des pseudo-labels via heuristique de détection de bursts EOG, ou les annotations MASS si disponibles (voir section 8).

## 2. Input / Output / Dataset

- **Input :** épochs de 30 secondes, 100 Hz, 3000 points par canal gardé.
- **Output :** label binaire par épochs — **REM** vs. **non-REM** (fusion de Wake, N1, N2, N3/N4).
- **Dataset :** Sleep-EDF Expanded 1.0.0 (PhysioNet), déjà téléchargé localement (~8.2 GB).
  - **Sleep Cassette (SC)** : 153 nuits, sujets sains, sans médicament. Split train/val/test **par sujet** (jamais par épochs, pour éviter la fuite entre fenêtres adjacentes de la même nuit).
  - **Sleep Telemetry (ST)** : 44 nuits (22 sujets × 2 nuits), une nuit placebo et une nuit temazepam par sujet. Utilisé comme jeu de test de généralisation (même modèle entraîné sur SC, pas de réentraînement).

### Comment séparer ST en placebo vs. temazepam (ajout suite au feedback de Melisa, TA)

Le nom de fichier seul (`ST7ssNJ0-PSG.edf`) ne dit **pas** quelle nuit est placebo vs. temazepam — il faut utiliser le fichier **`ST-subjects.xls`** fourni par PhysioNet (https://physionet.org/content/sleep-edfx/1.0.0/ST-subjects.xls), qui a une colonne indiquant, par sujet, quel numéro de nuit est la nuit placebo (l'autre nuit = temazepam).

**Évaluation à faire en 3 volets, pas juste SC→ST global :**
1. SC → ST-placebo (isole l'effet du changement de distribution/conditions d'enregistrement seul)
2. SC → ST-temazepam (changement de distribution + effet du médicament)
3. Comparer 1 et 2 : l'écart entre les deux isole l'effet du temazepam.

Aucun réentraînement requis — juste diviser les 44 nuits ST en deux listes (22 placebo / 22 temazepam) avant de calculer les métriques, et rapporter les métriques séparément sur chaque liste.

### Résultats du Jalon 0 — structure réelle des fichiers `.xls` (confirmée, 2026-11-05)

**`SC-subjects.xls`** : colonnes `subject, night, age, sex (F=1), LightsOff`, 153 lignes. **78 sujets uniques** (ids de 0 à 82, avec des trous dans la numérotation — ne pas supposer une séquence continue). **3 sujets n'ont qu'une seule nuit** (subject 13, 36, 52) au lieu de 2 → `splits.py` doit grouper par `subject_id` sans supposer exactement 2 nuits par sujet.

**`ST-subjects.xls`** : fichier avec **2 lignes d'en-tête fusionnées** (pas une simple ligne d'en-tête) — `pd.read_excel(..., engine="xlrd")` seul donne des noms de colonnes inutilisables (`"Unnamed: 1"`, etc.). Lecture correcte : `pd.read_excel(path, engine="xlrd", header=None, skiprows=2, names=["subject", "age", "sex", "placebo_night", "placebo_lights_off", "temazepam_night", "temazepam_lights_off"])`. Donne exactement **22 sujets** (ids `[1,2,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,24]` — trous à 3 et 23, commence à 1 pas 0). Colonnes `placebo_night`/`temazepam_night` contiennent le numéro de nuit (1 ou 2) — **vérifié complémentaires pour les 22 sujets** (`placebo_night + temazepam_night == 3` toujours vrai, aucune incohérence).

→ `composition.py` doit utiliser cette lecture exacte (pas de devinette de colonnes), et `splits.py` doit gérer les sujets SC à 1 seule nuit sans planter.

### Résultats du Jalon 1 — pipeline EDF confirmé, `edf_loader.py` complet et testé (2026-11-06)

`src/sleep_rem/data/edf_loader.py` est maintenant entièrement implémenté (`find_hypnogram_path`, `load_raw_and_annotations`, `get_channel_data`, `segment_epochs`, `trim_wake_buffer`, `build_record_arrays`) et testé (21 tests `pytest`, dont des tests purs sans dataset réel pour la logique d'appariement de fichiers et le trim). Résultats confirmés sur de vraies données (échantillons `SC4001E0` et `ST7011J0`) qui conditionnent le reste du pipeline :

- **Noms de canaux** : `"EEG Fpz-Cz"`, `"EEG Pz-Oz"`, `"EOG horizontal"` sont des chaînes **identiques** entre SC et ST (aucune normalisation nécessaire dans `get_channel_data`). SC a en plus `Resp oro-nasal`/`EMG submental`/`Temp rectal`/`Event marker` ; ST a en plus `EMG submental`/`Marker` — non utilisés, donc ignorés via `mne.io.read_raw_edf(..., include=CHANNEL_NAMES)`, ce qui évite au passage tout problème de canaux à fréquences d'échantillonnage différentes dans le même fichier.
- **Durées des blocs d'annotation** : jamais uniformément 30s (un bloc peut couvrir plusieurs minutes, voire plusieurs heures), mais **toujours un multiple exact de 30s** — `segment_epochs()` découpe chaque bloc en sous-époques de 30s plutôt que de traiter 1 bloc = 1 époque.
- **Padding en fin de fichier (SC)** : le dernier bloc du hypnogramme peut dépasser la fin réelle du signal PSG (ex. `SC4001EC-Hypnogram.edf` dépasse de 6900s). `mne` le détecte et le tronque automatiquement lui-même (`raw.set_annotations` émet `"Limited N annotation(s) that were expanding outside the data range"`) — dans l'échantillon testé, ce bloc en trop était de toute façon `"Sleep stage ?"` (déjà exclu de `STAGE_TO_BINARY`). `segment_epochs()` garde quand même une vérification défensive des bornes, au cas où un autre fichier se comporterait différemment.
- **Trou en fin de fichier (ST)** : à l'inverse, le hypnogramme ST peut s'arrêter **avant** la fin réelle du signal (portion finale non annotée) — sans impact, puisqu'on ne génère des époques qu'à partir des blocs annotés.
- **`trim_wake_buffer()`** doit utiliser les labels de stade **bruts** (`"Sleep stage W"`, pas la version binarisée) pour trouver la bordure Wake/sommeil — `STAGE_TO_BINARY` fusionne Wake et tout le NREM dans la même classe, donc chercher "la première époque non-Wake" sur les labels binarisés trouverait en réalité la première époque REM, pas la première époque de sommeil.
- **Validation chiffrée sur `SC4001E0`** : 2650 époques avant trim (fraction REM 4.7%, à cause d'une période de Wake initiale de 8.5h) → **841 époques après trim** (fraction REM **14.9%**), confirmant que `trim_wake_buffer` a l'effet attendu de rapprocher la proportion de REM des ~20% typiquement rapportés dans la littérature.
- **Vérification visuelle** (`notebooks/00_eda_hypnogram_vs_signal.ipynb`) : transition du hypnogramme exactement alignée avec le découpage en époques (aucun décalage), EEG visiblement désynchronisé (amplitude plus faible/régulière) en entrant en REM, pics EOG plus marqués/irréguliers pendant le REM — cohérent avec la physiologie attendue.
- **Note d'environnement** : exécuter le notebook nécessite un kernel Jupyter qui pointe vers `.venv` de **ce** repo, pas celui du dossier parent — un kernel dédié `sleep-rem` a été enregistré (`python -m ipykernel install --user --name sleep-rem`) pour éviter un `ModuleNotFoundError: sleep_rem` si Jupyter trouve un autre kernel "python3" par défaut sur la machine.

### Résultats du Jalon 2 — cache complet des 197 nuits + splits (2026-11-11)

Le dataset complet (153 SC + 44 ST) est maintenant indexé, mis en cache, et splitté. Nouveaux modules : `src/sleep_rem/data/recordings_index.py` (construit `recordings.parquet`) et `src/sleep_rem/data/splits.py` (ajoute la colonne `split`), tous deux testés (21 tests au total entre les deux), plus `scripts/preprocess.py` qui orchestre tout. 43 tests `pytest` au total dans le projet.

- **`data/metadata/recordings.parquet`** : 197 lignes, colonnes `record_id, dataset, subject_id, night, condition, psg_path, hyp_path, split`. `record_id` = préfixe de 7 caractères du nom de fichier (ex. `"SC4001E"`), identique à celui utilisé par `find_hypnogram_path` depuis le Jalon 1 — unique sur les 197 lignes, aucune collision entre préfixes SC et ST.
- **Parsing du nom de fichier** : confirmé sur les 197 nuits (pas juste les 2 échantillons du Jalon 1) — `subject_id` et `night` s'extraient des mêmes positions (`code[3:5]`, `code[5]`) peu importe SC ou ST, seul le préfixe d'étude (3 lettres) change.
- **Mise en cache (`data/processed/*.npz`)** : **197/197 nuits traitées avec succès en 6 min 58 s**, **aucun enregistrement à 0 époque**. Signal sauvegardé en `float32` (mne retourne du `float64` par défaut) — **3.4 GB** au total sur disque pour les 197 nuits. Le script est "reprenable" : une nuit déjà en cache n'est pas reparsée (juste ses labels sont rechargés pour les compteurs), ce qui permet de relancer `scripts/preprocess.py` sans tout refaire si une exécution précédente s'est arrêtée en cours de route.
- **Fractions REM globales** : **SC = 13.2%** (195 479 époques), **ST = 19.7%** (42 471 époques) — du même ordre de grandeur, pas d'écart qui indiquerait un bug. (Pour rappel, l'échantillon unique `SC4001E0` du Jalon 1 donnait 14.9% après trim — l'agrégat sur tout SC est cohérent avec ça.)
- **Splits** : `split_sc_by_subject()` divise les 78 sujets SC (jamais les nuits individuellement) en train/val/test (70/15/15 visé) → **train=108, val=24, test=21 nuits** sur 153 (l'écart aux proportions exactes vient du fait que 153 nuits ne se divisent pas exactement, et que 3 sujets n'ont qu'une seule nuit à répartir). **Vérifié : aucun sujet SC n'apparaît dans plus d'un split** — le garde-fou anti-fuite de données le plus important du projet. `split_st_by_condition()` assigne `split="test"` à toutes les 44 nuits ST (généralisation uniquement, jamais d'entraînement) ; la distinction placebo/temazepam reste dans la colonne `condition` existante.

### Décisions de méthodologie confirmées suite à la review de code de Mathieu (2026-11-19)

Mathieu a fait relire le code de l'équipe via une session ChatGPT et a soulevé plusieurs
points. Les décisions suivantes ont été confirmées en équipe (voir aussi la section 2
ci-dessus pour le contexte dataset):

- **Classe 0 = Wake + NREM, pas NREM seul.** Notre classification binaire est **REM
  contre Wake+N1+N2+N3/N4 fusionnés** (déjà énoncé en section 2, mais à garder explicite
  dans toute présentation des résultats), pas "REM vs NREM" au sens strict, qui
  exclurait le Wake. C'est une décision pragmatique assumée, pas un oubli : refaire les
  labels pour exclure le Wake (ou passer à 3 classes Wake/NREM/REM) ajouterait de la
  complexité sans justification suffisante vu le temps disponible. Si le temps le
  permet au Jalon 4, une évaluation secondaire limitée aux seules époques REM/NREM
  (Wake exclu) pourrait être ajoutée sans réentraîner les modèles, mais elle demande
  de retrouver les stades bruts (non conservés dans le cache binarisé actuel,
  `labels_bin` dans `data/processed/*.npz`), donc pas garanti si le temps manque.
- **Les 44 nuits ST sont appariées, pas deux échantillons indépendants.** Les 22 sujets
  ST ont chacun une nuit placebo ET une nuit temazepam (voir `assign_st_condition()`
  dans `recordings_index.py`), donc toute comparaison placebo vs. temazepam au Jalon 4
  doit être traitée comme un design appairé (mêmes sujets dans les deux conditions). Au
  minimum, on rapporte les métriques séparément par condition (section 2) ; si on reste
  au niveau descriptif (ce qui est acceptable pour ce projet), on évite les conclusions
  inférentielles/causales fortes qui demanderaient un vrai test statistique appairé.
- **Le buffer de 30 minutes de Wake (`WAKE_BUFFER_MIN` dans `config.py`) est conservé
  tel quel**, c'est un protocole courant dans la littérature sur Sleep-EDF (utilisé
  notamment par AttnSleep et par le prétraitement de TinySleepNet/Supratak). **Mise en
  garde importante à garder en tête pour l'interprétation des résultats** : ce trim
  utilise les annotations de référence (hypnogramme humain) pour délimiter la période
  de sommeil, nos résultats démontrent donc la capacité à distinguer REM/non-REM sur
  des époques déjà localisées dans le sommeil, **pas encore** un système capable de
  détecter le REM de façon totalement autonome sur un enregistrement brut non annoté de
  bout en bout. Cet objectif d'autonomie complète reste intéressant à garder en tête
  pour la suite du projet. Une analyse de sensibilité (tester une autre durée de buffer)
  est jugée facultative et, si elle est faite, est prévue en fin de Jalon 4 une fois la
  grille d'expériences complète.
- **`configs/data/sc_plus_st.yaml` n'est pas utilisé.** Décision de garder SC et ST
  séparés pour toutes les expériences principales (SC pour train/val/test, ST réservé à
  l'évaluation de généralisation, jamais pour entraîner ou régler des
  hyperparamètres), voir le commentaire mis à jour directement dans ce fichier YAML.

### Résultats du Jalon 3 — Piste C (AttnSleep), intégration réelle sur SC (2026-11-25)

MRCNN/AFR/TCE/AttnSleep (C.1-C.5) étaient déjà implémentés et testés hors ligne ; cette
étape (C.6) branche enfin le modèle sur les vraies données SC via le harnais partagé de
Mathieu (`training/train.py::train_torch_model`, PR fusionnée le 23/11) et confirme que
tout l'assemblage fonctionne de bout en bout sur GPU.

- **Script** : `scripts/02_train_attnsleep_poc.py` (autonome, écrit avant que
  `scripts/run_experiment.py` ne soit implémenté, voir plus bas section 3 pour
  l'implémentation complète de `run_experiment.py` depuis) : `composition.py` (données
  déjà normalisées) → `models/registry.py["attnsleep"]` → `WeightedCrossEntropy` (poids
  de classe calculés sur SC-train seulement) → `train_torch_model` → `evaluation/metrics.py`
  contre `majority_class_floor`. Flags `--smoke` (sous-ensemble, 3 époques) et `--epochs`
  (surcharge sur données complètes) utilisés pour valider le pipeline et chronométrer
  avant de lancer le run de référence (100 époques).
- **Bug trouvé en cours de route** : `configs/model/attnsleep.yaml` et `cnn1d.yaml`
  écrivaient `lr: 1e-3` - PyYAML (résolveur YAML 1.1) ne reconnaît ce format comme un
  float que s'il y a un point décimal ou un exposant à 2 chiffres, donc `1e-3` était lu
  comme une **chaîne de texte**, faisant planter `torch.optim.Adam(lr=...)` avec un
  `TypeError` peu clair. Corrigé en `1.0e-3`/`1.0e-4` dans les 2 fichiers.
- **Résultat (100 époques, batch 128, config `eeg_eog`, RTX 2080 Ti, ~37 min)** sur
  SC-val : **macro-F1 = 0.849** (plancher classe majoritaire : 0.464), **kappa = 0.70**
  (dans la zone d'accord inter-expert typique citée en section 6), rappel REM = 0.939,
  précision REM = 0.623. Le modèle bat largement le plancher - critère de "Jalon 3
  terminé" pour la Piste C atteint. Le déséquilibre rappel/précision (favorise le rappel)
  est cohérent avec la pondération de classe (poids REM ≈ 3.95×) et le compromis
  recherché pour cette tâche (mieux détecter trop de REM que pas assez).
- **Rappel important** : comme noté plus haut, ce résultat utilise le découpage en
  époques basé sur les annotations de référence (trim de Wake inclus) - pas encore une
  évaluation de bout en bout sur un enregistrement brut non annoté.

## 3. Structure du projet (design config-driven)

Le besoin : pouvoir alterner facilement entre familles de modèles et compositions de dataset (SC, ST, SC+ST, ST-placebo, ST-temazepam, etc.) sans dupliquer des scripts par combinaison. La clé : traiter **composition du dataset**, **canaux**, et **modèle** comme 3 axes indépendants, composés à l'exécution plutôt que câblés en dur.

```
sleep-rem-detection/
├── doc/ARCHITECTURE.md              # ce fichier
├── configs/
│   ├── data/            # sc.yaml, st_all.yaml, st_placebo.yaml, st_temazepam.yaml, sc_plus_st.yaml
│   ├── channels/         # eeg_only.yaml, eog_only.yaml, eeg_eog.yaml
│   └── model/            # classical_lr.yaml, classical_rf.yaml, xgboost.yaml, cnn1d.yaml, attnsleep.yaml
├── data/
│   ├── raw/                         # EDF bruts (SC + ST), inchangés
│   ├── metadata/
│   │   ├── ST-subjects.xls
│   │   └── recordings.parquet       # LA table pivot — une ligne par nuit
│   └── processed/                   # cache des épochs prétraités, un fichier par nuit
├── src/sleep_rem/
│   ├── data/
│   │   ├── edf_loader.py            # EDF+Hypnogram -> épochs 30s alignées
│   │   ├── composition.py           # filtre recordings.parquet selon la config "data/"
│   │   └── splits.py                # split train/val/test PAR SUJET, caché
│   ├── features/classical_features.py   # Welch PSD, Hjorth
│   ├── models/
│   │   ├── registry.py              # dict {nom -> constructeur}
│   │   ├── classical.py / cnn1d.py / attnsleep/{mrcnn,afr,tce,model}.py
│   ├── training/{train.py, train_classical.py, losses.py}
│   └── evaluation/metrics.py
├── scripts/
│   ├── preprocess.py                # raw EDF -> cache + construit recordings.parquet
│   ├── run_experiment.py            # UN SEUL point d'entrée (voir plus bas)
│   └── run_all_experiments.sh       # boucle sur toute la grille pour le rapport
└── results/
    ├── runs/<timestamp>/            # config snapshot + checkpoint + metrics.json par run
    └── comparison_table.csv         # une ligne par (modèle, canaux, train-on, eval-on)
```

**Mécanisme central :** `data/metadata/recordings.parquet` contient une ligne par nuit, colonnes `subject_id, dataset (SC/ST), condition (None/placebo/temazepam), night, filepath`. Construite une seule fois (raw EDF + `ST-subjects.xls`) par `scripts/preprocess.py`. Toute composition (SC, ST, SC+ST, ST-placebo, même SC+ST-placebo) devient un filtre sur cette table :

```yaml
# configs/data/st_placebo.yaml
filter: "dataset == 'ST' and condition == 'placebo'"
split: test_only   # pas de train/val, c'est un jeu de généralisation
```

**Modèles via registre** (`src/sleep_rem/models/registry.py`) : mappe un nom de config (`"attnsleep"`, `"cnn1d"`, `"classical_rf"`, `"xgboost"`) à un constructeur. Ajouter un modèle plus tard ne touche à rien d'autre — un nouveau fichier + une entrée dans le registre.

**Point d'entrée unique :**
```bash
python scripts/run_experiment.py \
  --model attnsleep --channels eeg_eog \
  --train-on sc --eval-on st_placebo,st_temazepam
```
Compose les trois configs, entraîne (ou charge un checkpoint existant pour cette combinaison), évalue sur chaque `--eval-on`, ajoute une ligne à `results/comparison_table.csv`. Cette table alimente directement les figures/tableaux du rapport final.

**Implémenté le 2026-11-25** (Étape 2 de la feuille de route Jalon 4) : dispatch selon la clé `family` de `configs/model/{model}.yaml` (`"torch"` → `training/train.py::train_torch_model`, `"classical"` → `training/train_classical.py::fit_classical` sur des features extraites par `features/classical_features.py::build_feature_matrix`). Checkpoint **déterministe** par combinaison (`results/runs/{model}__{channels}__{train_on}/`, pas un timestamp) : un rerun de la même combinaison recharge le checkpoint au lieu de réentraîner (sauf `--force`), même logique "reprenable" que `cache_all_records()`. `--epochs` surcharge `n_epochs` pour des runs courts de test. Testé de bout en bout (9 tests, `tests/test_run_experiment.py`) : famille `torch` validée réellement (AttnSleep) ; famille `classical` testée contre des dépendances factices en attendant que `features/classical_features.py`/`training/train_classical.py` (Piste A, Rudy) soient implémentés - la vraie branche plantera avec un `ImportError` explicite tant que ce n'est pas fait.

**Références de design (à citer dans la méthodologie du rapport si utile) :** *Designing Machine Learning Systems* (Chip Huyen, O'Reilly) pour la vue d'ensemble (séparation données brutes/transformées, comparaison reproductible de familles de modèles) ; *Machine Learning Design Patterns* (Lakshmanan, Robinson & Munn, O'Reilly) pour le vocabulaire de patterns déjà appliqués ici : *Repeatable Splitting* (split par sujet), *Transform* (`classical_features.py` séparé du reste), *Checkpoints* (reprise après déconnexion sur Colab), *Workflow Pipeline* (`run_experiment.py`).

## 4. Approche ML — familles de modèles à comparer

Pour **chacune** des trois configurations de canaux (EEG / EOG / EEG+EOG), familles retenues :

1. **Baseline classique** : spectral band power (Welch PSD) + paramètres de Hjorth → régression logistique ou random forest.
2. **XGBoost / LightGBM sur les mêmes features classiques** — ajout quasi gratuit (réutilise les features déjà extraites), bien représenté dans la littérature revue (Nateghi et al. 2024, Samaee et al. 2025), tourne en quelques minutes sur CPU. Renforcement simple du volet "classique".
3. **1D-CNN léger** sur le signal brut (inspiré de DeepSleepNet, simplifié).
4. **AttnSleep** (ajouté suite au feedback de Laurent, TA, qui demandait une comparaison avec une architecture transformer) — voir section 5 pour les détails d'adaptation.

**4e famille optionnelle (à choisir, pas encore décidé) :**
- **TinySleepNet** (CNN + GRU léger) — référence établie, code public, comble le trou "aucun modèle récurrent" dans le plan actuel. Choix à faible risque.
- **Mamba/SSM** (ex. GamSleepNet, ~31K paramètres, 87.9% accuracy sur Sleep-EDF) — angle plus original pour le rapport, complexité linéaire vs. quadratique pour l'attention, mais **risque concret** : les implémentations Mamba dépendent de noyaux CUDA compilés dont la compatibilité avec la RTX 2080 Ti (architecture Turing, plus ancienne) n'est pas garantie — **à tester tôt** (avant de s'engager) si ce choix est retenu.
- Conseil : ajouter XGBoost presque sans coût (déjà listé ci-dessus), choisir un seul de TinySleepNet ou Mamba pour cette 4e famille optionnelle.

## 5. AttnSleep — architecture et plan d'adaptation

Source : Eldele et al. (2021), IEEE TNSRE. Code public : https://github.com/emadeldeen24/AttnSleep (PyTorch 1.4 — **décision : réimplémenter les 3 blocs comme `nn.Module` neufs plutôt que vendoriser/porter le repo**, le scaffold maison du repo coûterait plus cher à migrer vers PyTorch 2.14 que de réécrire MRCNN/AFR/TCE directement sur le harnais d'entraînement déjà prévu pour le CNN1D).

**Architecture (3 blocs), à garder tel quel :**
1. **MRCNN** — deux branches convolutives parallèles sur le signal brut 1D (30s @ 100Hz = 3000 points). Grand noyau (kernel=400) → bande delta. Petit noyau (kernel=50) → alpha/theta. 3 conv + 2 maxpool par branche, BatchNorm, GELU, dropout. Ces tailles de noyau sont déjà calibrées pour 100 Hz = notre dataset exact, aucun recalcul nécessaire.
2. **AFR (Adaptive Feature Recalibration)** — bloc résiduel squeeze-and-excitation.
3. **TCE (Temporal Context Encoder)** — 2 blocs empilés de multi-head attention sur convolutions causales (pas de LSTM → entraînement rapide, parallélisable). Hyperparamètres calibrés sur Sleep-EDF : **5 têtes, d=80**.

**Changements requis pour notre tâche binaire :**
- Couche de sortie : softmax **2 classes** au lieu de 5.
- Fonction de perte : remplacer leur perte pondérée à 3 hyperparamètres (a,b,c, calibrée pour le problème N1/N3) par une cross-entropy pondérée simple (poids ∝ inverse fréquence de classe, REM ≈ 20%) ou une focal loss si besoin.
- EOG seul : aucun changement de forme (même input 1D 3000 points), se branche directement.
- EEG+EOG combiné : empiler comme canaux d'entrée au premier Conv1D (`in_channels=3`, un seul MRCNN) — plus simple que dupliquer le MRCNN en deux branches.
- Prétraitement : ne garder que 30 min de Wake avant/après la période de sommeil (réduit le déséquilibre).
- Validation : garder notre split train/val/test par sujet (pas besoin du 20-fold LOSO complet du papier original).

**Entraînement (référence du papier) :** PyTorch, batch 128, Adam (lr 1e-3 → 1e-4 après 10 époques, weight decay 1e-3), ~100 époques. Rapide car pas de LSTM — cohérent avec notre budget de calcul (RTX 2080 Ti, <1h/run visé).

## 6. Métriques

- **Macro-F1** (métrique principale, robuste au déséquilibre de classe — REM ≈ 20% des épochs)
- Précision, rappel, F1 spécifiquement pour la classe REM
- **Cohen's kappa (κ)** — comparer à l'accord inter-expert typique (0.7–0.8 pour le scoring 5 classes)
- Matrice de confusion
- Accuracy globale (secondaire, descriptive seulement)
- Tout ce qui précède, rapporté séparément par : (a) configuration de canal (EEG/EOG/EEG+EOG), (b) population (SC test, ST-placebo, ST-temazepam) — colonnes de `results/comparison_table.csv`.

## 7. Ressources de calcul

Workstation locale avec GPU NVIDIA RTX 2080 Ti, PyTorch 2.14 + CUDA 12.6 déjà configuré. Dataset déjà téléchargé (~8.2 GB). Backup : Google Colab, cluster Valeria (fourni par le cours).

## 8. Accès dataset externe — MASS (statut : en attente)

Email envoyé à `mass.cnmtl@ssss.gouv.qc.ca` (cc `ceams.cnmtl@ssss.gouv.qc.ca`) pour demander l'accès au type de données "Biosignals and sleep stages", en vue de l'extension phasique/tonique optionnelle. **Point bloquant potentiel soulevé dans l'email** : MASS demande une attestation de comité d'éthique de la recherche (REB) pour ce type de données, qu'un projet de cours n'a généralement pas — question posée directement à MASS, et à vérifier en parallèle avec Cem Subakan/TAs si le cours dispose d'une attestation-cadre. **Si pas de réponse/accès à temps : se contenter de Sleep-EDF seul pour l'extension phasique/tonique** (via pseudo-labels EOG, voir section 1), ce qui ne bloque aucun des deux objectifs principaux.

## 9. Historique des retours des TAs (déjà intégrés ci-dessus)

- **Laurent** : proposition approuvée telle quelle ; demande d'ajouter une comparaison avec une architecture transformer une fois le pipeline classique/ML fonctionnel. Revue suggérée : https://arxiv.org/html/2507.02320v1. AttnSleep retenu comme choix (hybride CNN-transformer, mono-canal, déjà benchmarké sur Sleep-EDF-20 avec Fpz-Cz — notre dataset exact).
- **Melisa** : suggestion de séparer l'évaluation ST en placebo vs. temazepam plutôt qu'un seul SC→ST global (voir section 2).
- Les deux suggestions n'ont pas pu être intégrées dans la proposition écrite avant la deadline du 19 octobre, mais l'équipe s'est engagée à les considérer en phase d'implémentation si le temps le permet — ce fichier sert de base à cet engagement.

## 10. Checklist de réalisme du projet (déjà validée dans la proposition)

- Données déjà téléchargées, pipeline de prétraitement direct, entraînement tient sur un GPU grand public en quelques heures au total.
- Dataset bien défini avec labels validés par des humains pour chaque épochs de 30s sur 197 nuits.
- Non-trivial : comparaison de canaux à cette échelle jamais testée, test de généralisation inter-population explicite, extension phasique/tonique optionnelle.
