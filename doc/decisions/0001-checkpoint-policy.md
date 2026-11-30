# ADR-0001 — Politique de sélection et de réutilisation des checkpoints

**Statut :** Proposé — accord de principe de Louis sur Discord, implémentation en attente de revue par PR.

**Date :** 2026-11-28

**Portée :** `scripts/run_experiment.py`, entraînement PyTorch et gestion des checkpoints.

## Contexte

Le point d'entrée commun `run_experiment.py` utilise un répertoire de checkpoint déterministe par combinaison `(model, channels, train_on)`.

Deux limites ont été identifiées :

1. Un checkpoint pouvait être réutilisé malgré une modification des hyperparamètres du YAML ou de la surcharge `--epochs`.
2. Les modèles PyTorch étaient initialement sauvegardés après leur dernière époque, même lorsqu'une époque précédente obtenait une meilleure macro-F1 sur validation.

Ces comportements compromettaient la traçabilité des entraînements et pouvaient rendre les comparaisons expérimentales moins fiables.

## Décisions retenues

### 1. Compatibilité des checkpoints

Avant de réutiliser un checkpoint, le runner compare sa configuration enregistrée avec la configuration effective demandée, incluant les surcharges de la ligne de commande.

En cas de métadonnées absentes, invalides ou incompatibles, le chargement est refusé avec une erreur explicite invitant à utiliser `--force`.

Aucun réentraînement automatique et silencieux n'est effectué.

Cette vérification s'applique aux familles PyTorch et classiques.

### 2. Sélection du meilleur modèle PyTorch

Le runner évalue la macro-F1 après chaque époque sur le split de validation de la composition d'entraînement (`SC-val` lorsque `train_on=sc`).

Les poids correspondant à la meilleure macro-F1 sont conservés et restaurés avant la sauvegarde du checkpoint final.

Le split `test` n'intervient jamais dans cette sélection. Il reste réservé à l'évaluation finale.

### 3. Séparation des responsabilités

`train_torch_model()` demeure un harnais générique d'entraînement et de validation.

La sélection du meilleur modèle est effectuée dans `run_experiment.py`, qui connaît déjà les métriques communes du projet.

L'optimiseur et le scheduler sont conservés entre les époques.

### 4. Organisation des checkpoints

Le répertoire déterministe conserve :

- `model.pt` ou `model.pkl` : poids du modèle PyTorch ou estimateur classique.
- `config.json` : configuration effective utilisée pour l'entraînement.
- `selection.json` : métadonnées de sélection, uniquement pour les modèles PyTorch.

Pour PyTorch, `config.json` identifie également la stratégie `best_val_macro_f1`.

`selection.json` contient notamment la meilleure époque et la macro-F1 obtenue.

Les métadonnées nécessaires au chargement sont vérifiées avant réutilisation.

## Alternatives écartées

- **Conserver la dernière époque :** celle-ci n'est pas nécessairement la meilleure selon la métrique principale.
- **Intégrer la sélection au harnais partagé :** cela introduirait une dépendance aux métriques dans un composant destiné à rester générique.
- **Réentraîner automatiquement en cas d'incompatibilité :** cela masquerait les changements de configuration et pourrait compromettre la reproductibilité des résultats.

## Conséquences et limites

**Avantages :**

- Meilleure cohérence des comparaisons entre CNN1D et AttnSleep.
- Réduction du risque de réutiliser un checkpoint incompatible.
- Traçabilité de la configuration et de l'époque retenue.
- Respect de la séparation entre validation et test.

**Compromis :**

- Les anciens checkpoints PyTorch doivent être réentraînés pour adopter le nouveau protocole.
- Le calcul de la macro-F1 exige actuellement un passage supplémentaire sur les données de validation à chaque époque.
- Le chargement peut être refusé si les métadonnées ont été perdues, même lorsque les poids sont encore utilisables.

**Limitations actuelles :**

- Les seeds ne sont pas encore contrôlées explicitement par le runner.
- La compatibilité ne vérifie pas automatiquement la version exacte du code source.
- Les checkpoints PyTorch sont destinés à la réutilisation pour l'évaluation, et non à une reprise exacte de l'entraînement avec l'état de l'optimiseur.

## Validation

La logique est couverte par les tests automatisés de `tests/test_run_experiment.py`, notamment pour la compatibilité des configurations, la sélection du meilleur modèle, la sauvegarde des poids et l'absence d'accès au split test pendant la sélection.

Un essai d'intégration sur les données Sleep-EDF réelles a été effectué le 28 novembre 2026 avec AttnSleep (eog_only), sur une nuit SC-train et une nuit SC-val, pendant deux époques sur CUDA. L'entraînement, la sélection selon la macro-F1 de validation et la sauvegarde des checkpoints ont fonctionné. Aucun accès à SC-test n'a été effectué. Cet essai confirme le fonctionnement du pipeline sur des données réelles, sans constituer une évaluation représentative des performances du modèle.
