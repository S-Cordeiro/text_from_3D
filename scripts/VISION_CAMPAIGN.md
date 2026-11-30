# Campagne vision sur Bentley

Le point d'entrée est `scripts/submit_vision_campaign.py`. Le code exécuté doit être
copié dans `CAMPAIGN/code/` avant soumission. Le script crée un manifeste immuable
avec les empreintes du code et soumet un job Slurm exclusif sur Bentley.

Ordre prévu :

1. Auditer tous les labels train/val de `data/random_8_views` : comptes réels,
   nombre d'objets, vues, résolutions, présence des images et empreintes des
   ground truths. Signaler les anciennes configurations incompatibles sans
   réécrire les résultats historiques.
2. Entraîner trois modèles depuis zéro, chacun pendant 80 époques : référence
   256/4, profondeur 256/6 et largeur 384/4. Trois classes et cinq object queries.
3. Depuis le **même meilleur checkpoint de la référence**, entraîner trois branches
   pendant 10 époques : contrôle gelé, dernier bloc DINO dégelé, deux derniers
   blocs dégelés. LR module vision 2e-5 et DINO 1e-6. La normalisation finale
   de DINO est entraînée avec ses derniers blocs. DINO reste en mode évaluation.
4. Exporter pour chaque meilleur checkpoint les prédictions, cibles, associations
   hongroises et métriques de chacune des 500 scènes de validation. Générer les
   résumés JSON et CSV.

Tous les essais utilisent la seed 1337, un batch effectif de 16, des microbatches
identiques de 4, bf16 et la même version des pertes. L'accumulation des gradients
sur microbatches ne reproduit pas exactement une loss calculée sur un batch de 16
(notamment sa normalisation de classification) ; elle est identique entre les
nouveaux essais. Ils ne doivent pas être comparés directement aux anciens runs
à deux classes. La moyenne de l'angle objet exclut correctement les sphères.
Une seule seed constitue une exploration, pas une preuve statistique.

Les jobs ont une durée maximale de deux heures. Une pause propre sauvegarde le
curseur des données, les poids, l'optimiseur, le scheduler et les RNG, puis soumet
le prochain job avec une dépendance `afterok`. Les exécutions sont limitées à
18h–8h Europe/Paris ; si nécessaire la suite est reportée à la nuit suivante.
Une erreur arrête la chaîne. Le plafond de 32 allocations (au plus 64 h réservées)
évite une resoumission infinie ; aucun job n'est soumis après achèvement.

Fichiers conservés : `manifest.json`, `dataset_audit.json`,
`jobs.jsonl`, logs Slurm, environnement pip, télémétrie GPU toutes les 30 s,
puis pour chaque essai `config.json`, `metrics.jsonl`, `status.json`, `train.log`,
`best.pt`, `last.pt`, `best_validation_predictions.jsonl.gz`.
Les métriques incluent les erreurs objets/caméras, la validation par nombre
 d'objets, le LR, le nombre de scènes vues, le temps écoulé et le pic mémoire GPU.
Les checkpoints incluent tous les poids DINO afin de rester autonomes.

Validation locale sans téléchargement :

```bash
.venv/bin/python -m scripts.check_vision_campaign
```

Elle vérifie les gradients sélectifs de DINO, le rejet de la collision de classes
et l'identité des poids CPU entre entraînement continu et arrêt/reprise, avec
accumulation et un dernier batch incomplet.

Après entraînement, le résumé peut être régénéré sans GPU :

```bash
.venv/bin/python scripts/summarize_vision_campaign.py CAMPAIGN
```

## Plusieurs machines (depuis le 30 novembre 2026)

Les autres nœuds de `SallesInfo` (lada, rolls, porsche…) ont le même GPU que
Bentley (RTX 4000 Ada 20 Go, 28 CPU) et voient le même home NFS ; seul `/Data` est
local. Slurm n'y déclare aucun GPU (`Gres=(null)`) : `--exclusive` réserve donc
toute la machine. Les heures autorisées s'appliquent à **toutes** ces machines.

1. Installer le venv (copie de celui de Bentley, CPU seulement, possible à toute
   heure) ; refuse une machine avec moins de 80 Go libres sur `/Data` :

   ```bash
   scripts/setup_campaign_nodes.sh lada rolls porsche   # depuis le portable
   ```

2. Créer la campagne avec `--nodes` : les essais sont répartis à tour de rôle dans
   l'ordre de priorité (un essai `initialize_from` suit la machine de son parent),
   et chaque machine a sa propre chaîne de jobs (`jobs_<nœud>.jsonl`,
   `--nodelist=<nœud>`) :

   ```bash
   python scripts/submit_vision_campaign.py CAMPAIGN --project ~/text_from_3D \
       --dataset ~/text_from_3D/data/occlusion_questions --plan vision_ablations \
       --nodes bentley,lada,rolls
   ```

Chaque machine extrait ses propres features DINO dans son `/Data` (~52 Go) lors de
sa première allocation. La première machine de `--nodes` écrit l'audit et les
baselines triviales ; les autres attendent l'audit. Chaque machine écrit
`status_<nœud>.json` à la fin de sa part ; la dernière écrit `status.json` et le
résumé complet. Une chaîne arrêtée se relance avec
`submit_vision_campaign.py CAMPAIGN --continue-campaign --node <nœud>`. Logs par
machine : `analysis_<nœud>.log`, `summary_<nœud>.log`, `features_<nœud>.log`,
`active_experiment_<nœud>.json`, `environment_<nœud>.txt`. Une campagne lancée sans
`--nodes` reste sur Bentley avec `jobs.jsonl`, comme avant.

## Campagne « data_scaling » (plan par défaut depuis le 8 novembre 2026)

`submit_vision_campaign.py --plan data_scaling` (défaut ; `--plan ablation` rejoue
la campagne du 6 novembre).

| Essai | Architecture | Scènes d'entraînement |
| --- | --- | --- |
| data2500 | 256/4 | 2 500 premières |
| data5000 | 256/4 | 5 000 premières |
| data10000 | 256/4 | 10 000 |
| width384_data10000 | 384/4 | 10 000 |

Tous les essais font **50 000 pas** (même calcul : 320, 160 et 80 époques), avec
une validation tous les 1 000 pas sur les mêmes 1 000 scènes de validation. Les
sous-ensembles sont imbriqués (`--train-scenes N` prend les N premières scènes
triées). `best.pt` est choisi sur la loss objets de validation (`objects_total` =
classe + position + rotation), pas sur le total dominé par la position caméra.

Après l'entraînement, pour chaque essai : export des prédictions puis
`python -m src.vision_metrics RUN`, qui écrit `best_validation_metrics.json`
(erreurs en unités et degrés, comptage, caméras), `best_validation_objects.csv`
et `best_validation_cameras.csv`. Le résumé de campagne écrit `summary.csv`
(une ligne par essai) et `curves.csv` (courbes alignées par pas).
`bash scripts/pull.sh` rapatrie ces CSV et les prédictions `.jsonl.gz`, sans
les poids.

Commande de soumission (sur Bentley, après copie du code dans `CAMPAIGN/code/`) :

```bash
.venv/bin/python scripts/submit_vision_campaign.py CAMPAIGN --project . --dataset data/occlusion_questions
```

## Campagne « dinov3_data_scaling » (15 novembre 2026)

`--plan dinov3_data_scaling` rejoue les quatre essais de `data_scaling` avec les mêmes
hyperparamètres, les mêmes données et la même seed. Seul le backbone gelé change :
DINOv3 ViT-S/16 (`--backbone dinov3_small`, poids
`timm/vit_small_patch16_dinov3.lvd1689m`, conversion timm officielle et non protégée
des poids Meta LVD-1689M) remplace DINOv2 ViT-S/14. Il faut `timm` (installé avec
`pip install --no-deps timm==1.0.22` pour ne pas toucher à torch).

Différence à garder en tête : avec des vues de 224 px, DINOv3 produit 14×14 = 196
tokens de patch par vue, contre 16×16 = 256 pour DINOv2 (patchs de 16 px au lieu de 14).
Le CLS et les 4 registres sont retirés. La normalisation (moyenne/écart-type ImageNet)
est identique. Le nombre de paramètres entraînables est le même (6,49 M pour 256/4).

Lancée dans `runs/vision_campaign_dinov3_data_scaling_20261115` :

```bash
C=runs/vision_campaign_dinov3_data_scaling_20261115
.venv/bin/python $C/code/scripts/submit_vision_campaign.py $C --project . \
    --dataset data/occlusion_questions --plan dinov3_data_scaling
```
