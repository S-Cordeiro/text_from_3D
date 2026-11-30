# Génération des questions multivues

Ce document explique comment [questions.py](../src/generate_data/questions.py)
produit le fichier `questions.json` de chaque scène du dataset
`occlusion_questions`. Aucun modèle de langage n'intervient : les questions
sont des **gabarits** (templates) remplis à partir de la vérité terrain 3D, et
les réponses sont **calculées géométriquement**.

## Vue d'ensemble

```text
Blender (generate_dataset.py)                    questions.py
───────────────────────────────                  ─────────────────────────────────────────
scène 3–4 objets, 8 caméras    ──►  ground_truth.json  ──►  1. faits de la scène
lancer de rayons (visibilité)        (+ visibilité)         2. tous les candidats valides (~500)
rendu des 8 vues PNG                                        3. tirage équilibré de 16 questions
                                                                       │
                                                                       ▼
                                                              questions.json
```

Le script n'a besoin que de `ground_truth.json` : on peut régénérer les
questions sans refaire le rendu
(`python src/generate_data/questions.py --dataset <dir> --overwrite`).

## Entrée : ce que contient `ground_truth.json`

- **Objets** : type (`cube`, `sphere`, `cylinder`), couleur nommée (6 couleurs),
  position monde (Z vers le haut). Toutes les tailles sont identiques.
- **Caméras** : position monde, matrice monde→caméra et intrinsèques
  (convention OpenCV), donc on peut projeter n'importe quel point 3D dans
  chaque image.
- **Visibilité** (par caméra et par objet), calculée par lancer de rayons
  avant le rendu : `visible_pixels` (pixels où l'objet est la première surface
  touchée), `unoccluded_pixels` (pixels qu'il couvrirait sans les autres
  objets), `visible_fraction` (rapport des deux) et `occluders` (pixels masqués
  par chaque autre objet).

## Étape 1 : les faits de la scène

La classe `SceneFacts` calcule une fois par scène :

1. **La projection** du centre de chaque objet dans chaque caméra : `(u, v)` en
   pixels et la profondeur.
2. **Un état de visibilité** par couple (caméra, objet), à trois valeurs :
   - `visible` : au moins ~200 px visibles (0,4 % de l'image) **et** au moins
     20 % de sa silhouette ;
   - `hidden` : au plus ~25 px visibles ;
   - `None` (ambigu) : entre les deux. Aucune question ne s'appuie sur un état
     ambigu.
3. **Un nom pour chaque objet**, le plus court qui soit non ambigu :
   `the cube` s'il n'y a qu'un cube, sinon `the red cube`. Un objet sans nom
   unique n'apparaît jamais dans le texte d'une question.

## Étape 2 : les candidats

Chaque gabarit est une fonction qui parcourt **toutes** les combinaisons
possibles (caméras, objets, paires…) et renvoie les questions dont la réponse
est nette. Il y a 26 gabarits, regroupés en 6 familles :

| Famille | Compétence | Exemple de question | Réponses possibles |
|---|---|---|---|
| A | Relations vues par une caméra | *From camera 3, is the cube in front of or behind the purple sphere?* | `left/right`, `in front/behind`, type d'objet |
| B | Visibilité, occultation | *Which object blocks the view of the cube from camera 3?* | `yes/no`, nombre, type d'objet |
| C | Disposition des caméras | *Which camera is higher, camera 5 or camera 1?* | `left/right`, `camera k` |
| D | Correspondance entre vues | *Which object can be seen from camera 2 but not from camera 1?* | `yes/no`, nombre, type, `camera k` |
| F | Changement de point de vue | *If you stood at the cube facing camera 0, would the red sphere be in front of you or behind you?* | `left/right`, `in front/behind` |
| G | Comparaisons métriques | *Which object is closest to the yellow sphere?* | `yes/no`, type, `45 degrees`… |

**Marges de sécurité.** Une relation trop proche de la frontière n'est jamais
posée, car la réponse dépendrait de détails invisibles à l'œil :

| Relation | Condition pour poser la question |
|---|---|
| gauche / droite dans l'image | écart horizontal ≥ 5 % de la largeur (11 px) |
| devant / derrière une caméra | une distance ≥ 1,10 × l'autre |
| plus proche entre objets | une distance ≥ 1,15 × l'autre |
| gauche / droite, devant / derrière d'un point de vue | angle à plus de 15° de la frontière |
| angle entre caméras | à moins de 12° d'un multiple de 45° |

Chaque gabarit porte aussi le drapeau `requires_multiview` lorsque certaines
réponses demandent logiquement une autre caméra (par exemple quand l'objet est
caché dans la vue citée). C'est une heuristique ; seule une ablation à une vue
mesure le besoin réel.

## Étape 3 : le tirage des 16 questions

Une scène produit typiquement ~500 candidats (504 pour l'exemple ci-dessous).
On en tire 16 ainsi :

1. choisir une **famille** au hasard (uniforme parmi celles qui ont encore des candidats) ;
2. choisir un **gabarit** de cette famille ;
3. choisir la **réponse la moins fréquente** jusque-là pour ce gabarit dans le
   split, puis un candidat ayant cette réponse ;
4. retirer ce candidat et son symétrique (« X à gauche de Y » et « Y à gauche
   de X » ne sont posés qu'une fois) ; un gabarit sert au plus 2 fois par scène.

**Équilibrage des réponses.** Un compteur par gabarit est partagé par toutes
les scènes d'un split. Après 30 questions, une réponse ne peut plus dépasser
1,2 / (nombre de réponses) des questions du gabarit : environ 60 % pour
`yes/no`. Sans cela, un modèle qui répond toujours `yes` ou `camera 0` aurait
un score trompeur.

**Reproductibilité.** Le générateur aléatoire est initialisé avec la graine de
la scène (`seed ^ 0x9E57`) : le même `ground_truth.json` donne toujours les
mêmes questions, que l'on passe par Blender ou par le script seul.

## Trois exemples réels

Scène `train/scene_000000` du dataset `occlusion_questions` : un cube bleu, une
sphère violette et une sphère jaune, vus par 8 caméras.

![Les 8 vues de la scène 0](../figures/questions-example.png)

### 1. Occultation (famille B) : *Which object is missing from the image of camera 4?* → `sphere`

Visibilité dans la caméra 4, lue dans `ground_truth.json` :

| Objet | `visible_pixels` | `visible_fraction` | État |
|---|---|---|---|
| cube bleu | 3 552 | 1,00 | visible |
| sphère violette | 1 904 | 1,00 | visible |
| sphère jaune | 0 (1 256 px masqués par le cube) | 0,00 | hidden |

Le gabarit `B_hidden` n'est posé que si aucun état n'est ambigu et
qu'**exactement un** objet est caché. La réponse est le type de cet objet.
Le même relevé produit une autre question de la scène :
*Which object blocks the view of the yellow sphere from camera 7?* → `cube`
(`B_occluder` : l'objet qui masque au moins 80 % de la partie cachée).

### 2. Objet caché, position relative (famille F) : *The yellow sphere cannot be seen from camera 4. From that camera, is it to the left or to the right of the purple sphere?* → `right`

On projette les centres 3D dans l'image de la caméra 4, **même si l'objet est
caché** :

| Objet | `u` (px) | profondeur (m) |
|---|---|---|
| cube bleu | 142 | 8,1 |
| sphère violette | 47 | 8,4 |
| sphère jaune (cachée) | 134 | 10,4 |

`134 − 47 = 87 px ≥ 11 px` : la sphère jaune est à droite de la sphère violette.
Cette question est impossible avec la seule image de la caméra 4 : il faut
localiser la sphère jaune dans les autres vues, puis la replacer dans celle-ci.
Le gabarit se limite donc aux objets à l'état `hidden`. Le tableau illustre
aussi la marge : le cube et la sphère jaune ne sont qu'à 8 px d'écart, donc
« la sphère jaune est-elle à gauche du cube ? » serait rejetée même si elle
était visible.

### 3. Changement de point de vue (famille F) : *If you stood at the cube facing camera 6, would the yellow sphere be on your left or on your right?* → `right`

Vue de dessus (plan XY), on calcule l'angle signé entre la direction
cube → caméra 6 et la direction cube → sphère jaune :

```text
angle = atan2(f × d, f · d)     f = caméra 6 − cube,  d = sphère jaune − cube
```

Un angle positif (sens trigonométrique) signifie « à gauche ». Ici l'angle vaut
**−45°**. Il est négatif et loin des frontières 0° et 180° (marge de 15°), donc
la réponse est `right`. Aucune caméra ne se trouve au cube : le modèle doit
reconstruire la scène puis s'y placer mentalement.

## Format de sortie

Chaque question de `questions.json` contient :

```json
{
  "id": "scene_000000_q00",
  "family": "F",
  "family_name": "perspective taking",
  "template": "F_hidden_side",
  "requires_multiview": true,
  "question": "The yellow sphere cannot be seen from camera 4. From that camera, is it to the left or to the right of the purple sphere?",
  "answer": "right",
  "params": {"camera": 4, "objects": ["sphere_002", "sphere_001"]}
}
```

`params` garde les identifiants des objets et caméras utilisés, ce qui permet
de vérifier une réponse ou d'analyser les erreurs. Les réponses forment un
vocabulaire fermé et sont évaluées par correspondance exacte, par famille et
par gabarit.

## Limites connues

- Les réponses « quel objet » donnent seulement le **type**. Dans l'exemple,
  *Which object blocks the view of the cube from camera 3?* a pour réponse
  `sphere` alors que la scène contient deux sphères : la réponse est juste, mais
  moins précise que la question.
- Les seuils (5 %, ×1,10, 15°…) sont choisis à la main ; ils excluent les cas
  ambigus mais aussi des cas faciles proches de la frontière.
- Gabarits et vocabulaire sont limités : le modèle apprend 26 formes de
  question, pas la langue en général.
