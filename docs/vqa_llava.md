# Premier VLM : LLaVA sur les questions multivues

> **Archive.** Le code LLaVA et Flamingo a été retiré du dépôt le 22 novembre 2026
> (le projet passe à MDETR). Une copie figée du code de ce run reste sur Bentley,
> dans `runs/vqa_llava_scene_20261115_1506/code`.

Synthèse du travail du 15 novembre 2026 : ajout des camera queries au modèle de
vision, script d'entraînement VQA, premier entraînement sur Bentley. Le
dataset `occlusion_questions` n'a pas été modifié.

## 1. Ce qui a changé dans le code

| Fichier | Changement |
|---|---|
| [src/models/vision/model.py](../src/models/vision/model.py) | `encode_scene` renvoie les 5 object queries puis les 8 camera queries, avant les têtes de prédiction : `(B, 13, d_model)`. `config_from_checkpoint` lit la config d'un checkpoint sans construire le modèle. |
| [src/models/vlm/model.py](../src/models/vlm/model.py) | `LLaVAModel(..., visual_tokens='objects' \| 'scene', projector='linear' \| 'mlp')` et `forward_features` (entrée par features pré-calculées). Le comportement par défaut est inchangé. |
| [src/train_vqa.py](../src/train_vqa.py) | Script d'entraînement et d'évaluation VQA (détails ci-dessous). |
| [scripts/check_vqa.py](../scripts/check_vqa.py) | Test CPU : masquage des cibles, évaluation, baseline aveugle, reprise exacte après interruption. |
| [scripts/vqa_bentley.sbatch](../scripts/vqa_bentley.sbatch), [scripts/submit_vqa_bentley.sh](../scripts/submit_vqa_bentley.sh) | Soumission Slurm avec code figé dans le run et resoumission automatique (au plus 8 allocations). |

**Pourquoi les camera queries.** Presque toutes les questions citent
« camera k ». La query caméra k est supervisée par la pose de la caméra k
(la loss garde l'ordre des vues, sans appariement hongrois) : le token
correspondant est donc identifié sans ambiguïté. Les object queries seules ne
contiennent aucune information explicite sur les caméras.

## 2. Comment le modèle est entraîné

```text
[5 object queries][8 camera queries]  Question: <question>\nAnswer: <réponse><|endoftext|>
└──── projecteur MLP → 13 tokens ───┘ └──── cibles ignorées (-100) ─────┘ └── loss ──────┘
```

- **Vision gelée, features en cache.** Le modèle de vision
  (`width384_data10000`, le meilleur de la campagne data-scaling : 3,8° d'erreur
  de rotation caméra) ne s'entraîne pas. Ses 13 queries sont calculées une fois
  par scène (`runs/vqa_features/`, environ 100 Mo). L'entraînement se réduit au
  GPT plus le projecteur, sur des séquences d'une cinquantaine de tokens.
- **GPT pré-entraîné, dégelé.** Le GPT 96M entraîné sur FineWeb-Edu
  (val loss 3,48). LR 5e-5 pour le GPT, 1e-3 pour le projecteur, warmup 500 pas
  puis cosinus jusqu'à 10 %, AdamW (0,9 ; 0,95), weight decay 0,01, clipping 1,0, bf16.
- **Projecteur.** LayerNorm → Linear(384→768) → GELU → Linear(768→768), comme
  LLaVA-1.5. La LayerNorm rend l'échelle des queries de vision sans importance.
- **Données.** 160 000 questions d'entraînement (10 000 scènes × 16), batch de
  64 questions tirées au hasard, 10 époques = 25 000 pas. Chaque question est une
  séquence indépendante : regrouper les 16 questions d'une scène dans une même
  séquence laisserait une question lire les réponses des précédentes.
- **Loss uniquement sur la réponse** (1 à 3 tokens) et `<|endoftext|>`. L'espace
  est placé dans la réponse (`" right"` est un seul token GPT-2).

## 3. Comment il est évalué

- **Classement des candidats (métrique principale).** Pour chaque question, on
  calcule la log-vraisemblance de toutes les réponses vues à l'entraînement pour
  ce gabarit (`left`/`right`, `camera 0`…`camera 7`, …) et on prend la meilleure.
  Aucune génération, aucune réponse hors vocabulaire.
- **Décodage glouton** (au plus 4 tokens, arrêt sur `<|endoftext|>`), en
  évaluation finale seulement : il vérifie que le modèle respecte le format.
- **Deux moitiés de validation.** Les scènes 0–499 sélectionnent `best.pt`, les
  scènes 500–999 servent uniquement au rapport. Le choix du checkpoint VQA ne
  biaise donc pas le chiffre rapporté. Le modèle de vision, lui, a été
  sélectionné sur les 1 000 scènes de validation (loss objets) : le biais est
  faible, mais il existe.
- **Baseline « a priori ».** La réponse la plus fréquente du gabarit à
  l'entraînement (`prior_baseline.json`). C'est ce qu'un modèle obtient sans
  rien regarder ni lire au-delà du gabarit. L'équilibrage des réponses du
  générateur la maintient basse.
- Résultats par famille (A, B, C, D, F, G) et par gabarit dans `metrics.jsonl`
  et `final_eval.json`. Prédictions par question dans `val_predictions.jsonl`.

## 4. Lancer un run

Sur Bentley, depuis la racine du projet :

```bash
bash scripts/submit_vqa_bentley.sh llava_scene                          # run de ce document
bash scripts/submit_vqa_bentley.sh blind --visual-tokens none           # baseline aveugle (texte seul)
bash scripts/submit_vqa_bentley.sh llava_objects --visual-tokens objects
bash scripts/submit_vqa_bentley.sh scratch --init scratch               # GPT initialisé au hasard
bash scripts/submit_vqa_bentley.sh scratch_10pct --init scratch --train-scenes 1000
```

Le run est créé dans `runs/vqa_<nom>_<date>/` avec une copie figée du code. Un
job qui atteint la fin de sa fenêtre sauvegarde `last.pt` (poids, optimiseur,
position dans les données) et se resoumet. Une fois fini, seul `best.pt`
(environ 400 Mo) est gardé, car le quota est presque plein (26,6 / 30 Go).

Test local : `python -m scripts.check_vqa`.

## 5. Résultats

Run `runs/vqa_llava_scene_20261115_1506` (job 4071) : 25 000 pas en 1h45 sur
une seule allocation, `best.pt` au pas 22 500.

| | Précision |
|---|---|
| Sélection (scènes 0–499) | 50,9 % |
| **Rapport (scènes 500–999)** | **48,4 %** (glouton : 48,5 %) |
| Réponse la plus fréquente du gabarit | 37,3 % |

Le décodage glouton produit toujours une réponse du vocabulaire (100 %) : le
format est appris.

Précision par famille (scènes 500–999) :

| Famille | Modèle | A priori |
|---|---|---|
| A — relations vues d'une caméra | 51,7 % | 41,6 % |
| B — visibilité, occultation | 61,7 % | 44,9 % |
| C — disposition des caméras | 33,6 % | 23,4 % |
| D — correspondance entre vues | 47,1 % | 33,5 % |
| F — changement de point de vue | 55,3 % | 50,1 % |
| G — comparaisons métriques | 46,2 % | 32,7 % |

![Précision de validation au fil de l'entraînement](../figures/vqa-llava-scene-curve.png)

### Lecture

**Ce qui marche un peu : les questions centrées sur les objets.**
`G_nearest_object` 75 % (a priori 32 %), `B_count` 72 % (40 %), `D_extreme_seen`
72 %, `B_occluder` 62 % (35 %), `A_closest` 60 % (33 %).

**Ce qui ne marche pas du tout : tout ce qui demande une orientation.**
Gauche/droite et angles sont au niveau du hasard : `A_side` 46 % (hasard 50 %),
`C_camera_side` 50 %, `F_ego_side` 49 %, `G_camera_angle` 20 % (a priori 20 %),
`C_higher` 48 % (deux réponses possibles, donc hasard 50 %).

**La baseline a priori est trop faible.** Elle donne la réponse la plus
fréquente du gabarit, sans lire la question. Or le texte seul suffit déjà à
éliminer des réponses. Sur `C_higher` (« Which camera is higher, camera 5 or
camera 1? »), le modèle répond **toujours** l'une des deux caméras citées
(399/399), mais la bonne seulement une fois sur deux : son avantage apparent
(48 % contre 14 %) vient entièrement de la lecture de la question. Sur
`C_next_camera`, il n'a jamais répondu la caméra de la question, qui est
toujours fausse. **On ne sait donc pas encore quelle part des 48 % vient de la
vision.** La baseline aveugle (`--visual-tokens none`) est la prochaine
expérience indispensable.

**L'optimisation n'est pas la seule cause, mais elle compte.** La loss
d'entraînement par token supervisé passe de 0,41 à 0,34, alors qu'un modèle au
hasard sur une réponse binaire (environ ln 2 sur le token de réponse et environ
0 sur `<|endoftext|>`) donne environ 0,35. C'est un ordre de grandeur, car les
réponses ont des longueurs et des nombres de choix différents. Le modèle fait
donc à peine mieux que le hasard, même sur le jeu d'entraînement : c'est du
sous-apprentissage, pas du surapprentissage. L'écart
sélection/rapport (50,9 contre 48,4) reste dans le bruit d'une seule seed.

### Hypothèses et expériences pour les départager

1. **La vision n'apporte presque rien** → baseline aveugle. Si elle atteint
   environ 45 %, presque tout le score vient du texte.
2. **Les 13 queries ne contiennent pas l'information utile** → remplacer les
   queries par la vérité terrain (positions des objets, poses des caméras,
   couleur) projetée par le même MLP. Si le modèle reste au hasard sur
   gauche/droite, le problème est le raisonnement et non la vision. Sinon, il
   faut de meilleurs tokens visuels.
3. **Le GPT apprend trop lentement** → LR GPT plus élevé (1e-4 à 3e-4) et plus
   d'époques. La loss d'entraînement descend encore à la fin.
4. **Pré-entraîné ou de zéro** → `--init scratch`, pour la question de départ
   sur l'utilité du pré-entraînement.

## 6. Limites connues

- **La couleur n'est pas supervisée** dans le modèle de vision : `class_id` ne
  code que le type. Les questions utilisent « the red cube » dès que deux objets
  ont le même type, et rien ne garantit que les object queries contiennent la
  couleur. Une tête de couleur (ou une sonde linéaire) réglerait la question
  sans toucher au dataset.
- **Aucune query n'est entraînée pour la visibilité** (familles B et D). Cette
  information est en principe déductible de la géométrie, mais difficile à
  extraire de 13 tokens.
- **Les réponses font un ou deux mots.** Le pré-entraînement ne peut aider qu'à
  lire la question. Pour mesurer son apport, la comparaison utile est
  « pré-entraîné contre de zéro » à quantité de données variable (`--init scratch`,
  `--train-scenes N`).
- **Une seule seed** : c'est une exploration, pas une mesure statistique.
- Le débit (environ 4,5 pas/s) est limité par la construction des batches en
  Python, pas par le GPU. On pourrait pré-tokeniser en tenseurs si les runs se
  multiplient.
