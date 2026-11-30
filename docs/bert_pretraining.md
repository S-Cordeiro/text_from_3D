# BERT 50M : RoPE, masquage à 30 % et Muon

Synthèse du travail du 22 novembre 2026. BERT sert d'encodeur de questions,
gelé, pour le modèle MDETR. Le premier run (96M, job 4158 du 16 novembre) avait
planté au démarrage sur un bug de device ; ce document décrit la nouvelle
version et son premier entraînement.

## 1. Ce qui a changé

| Point | Avant | Maintenant |
| --- | --- | --- |
| Taille | 96M (8 couches, largeur 768) | **51,3M** (8 couches, largeur 512, 8 têtes de 64) |
| Positions | embeddings appris (`wpe`) | **RoPE** dans chaque couche d'attention, base 10 000 |
| Masquage | 15 % des tokens | **30 %**, comme ModernBERT (toujours 80 % `[MASK]`, 10 % aléatoire, 10 % inchangé) |
| Optimiseur | AdamW pour tout | **Muon** pour les matrices cachées, **AdamW** pour le reste |
| Environnement Bentley | Python 3.9, torch 2.8 | Python 3.12, torch 2.14.1 (pour `torch.optim.Muon`) |

**Répartition des 51,3M paramètres.**

| Groupe | Paramètres | Optimiseur |
| --- | --- | --- |
| Embedding 50 304 × 512, partagé avec la sortie MLM | 25,8M | AdamW, lr 8e-4, weight decay 0,01 |
| Matrices des 8 blocs (QKV, projection, SwiGLU) + couche dense de la tête MLM | 25,4M | Muon, lr 0,02, momentum 0,95 (Nesterov) |
| Biais, gains de LayerNorm, biais de sortie | 0,09M | AdamW, sans weight decay |

La moitié du modèle est l'embedding, à cause du vocabulaire GPT-2. Le corps du
transformer fait 25M paramètres.

**Muon** remplace le momentum de chaque matrice G = U S Vᵀ par environ U Vᵀ,
calculé par 5 itérations de Newton-Schulz en bfloat16 : toutes les directions de
la mise à jour avancent d'un pas comparable. La mise à jour est multipliée par
√max(1, lignes/colonnes). Les deux optimiseurs suivent le même calendrier :
warmup linéaire sur 2 000 pas, puis décroissance cosinus jusqu'à 10 % du pic.

**RoPE** fait tourner chaque paire de canaux des requêtes et des clés d'un angle
proportionnel à la position : le score q·k ne dépend que de l'écart entre les
deux positions. Il n'y a plus de table de positions apprise.

## 2. Fichiers

| Fichier | Contenu |
| --- | --- |
| [src/models/blocks.py](../src/models/blocks.py) | `RotaryEmbedding`, `apply_rotary` ; `SelfAttention` et `AttentionBlock` acceptent `rotary=(cos, sin)`. Sans cet argument, vision et MDETR ne changent pas. |
| [src/models/language/bert.py](../src/models/language/bert.py) | Nouvelle taille, RoPE, `mask_tokens` à 30 %, `muon_parameters()`, `configure_optimizers` qui renvoie `(muon, adamw)`. |
| [src/train_bert.py](../src/train_bert.py) | Options `--adam-lr`, `--muon-lr`, `--muon-momentum`, `--muon-weight-decay`, `--min-lr-ratio` ; deux états d'optimiseur dans `last.pt`. |
| [scripts/check_bert.py](../scripts/check_bert.py) | Tests CPU ajoutés : taille, chaque paramètre dans un seul optimiseur, RoPE (score fonction de l'écart seul), orthogonalisation de Muon. |

Test local : `python -m scripts.check_bert`. Tous les tests passent, en local
et sur Bentley.

## 3. Environnement Bentley

`torch.optim.Muon` existe depuis torch 2.9, qui exige Python 3.10 ou plus ; Bentley
n'avait que Python 3.9. `uv` installe Python 3.12.9 et un nouveau venv sur `/Data`
(hors quota) : torch 2.14.1+cu130, transformers 5.18, mêmes versions qu'en local.
`~/text_from_3D/.venv` pointe vers `/Data/samuel.cordeiro/text_from_3D_venv_py312`.
L'ancien venv reste dans `/Data/samuel.cordeiro/text_from_3D_venv` : remettre le
lien sur lui suffit à revenir en arrière. Gels des versions :
`requirements-bentley-freeze.txt` (nouveau) et
`requirements-bentley-freeze-py39-torch28.txt` (ancien).

## 4. Run lancé

```bash
bash scripts/submit_bert_bentley.sh mlm50m_muon_rope
```

Run `runs/bert_mlm50m_muon_rope_20261122_1808`, job 2190, démarré le dimanche
22 novembre à 18:08. Une passe sur `data/language` + `data/language_extra` :
3,84 milliards de tokens, 58 624 pas de 65 536 tokens (micro-batch 64 × 256,
4 pas d'accumulation), `--compile`.

Premiers pas : perte 10,57 au pas 50, 9,52 au pas 100 ; 122 000 tokens/s ;
13,7 Go de mémoire GPU sur 20. À ce débit, la passe complète prend environ 8 h 45,
soit 5 allocations de deux heures. Le job se resoumet seul, au plus 12 fois.
Le run peut donc finir dans la nuit du dimanche au lundi, avant 08:00.

À la fin : `bert_final.pt` (poids et configuration) et `status.json`. Suivi :
`metrics.jsonl` (perte, précision MLM, débit) et validation tous les 1 000 pas sur
40 batchs fixes de `data/language/val_*.npy`.

## 5. Points d'attention

- Les hyperparamètres (lr Muon 0,02, lr Adam 8e-4, warmup 2 000 pas) sont des
  valeurs usuelles, pas réglées sur ce modèle. Pas de run de comparaison avec
  AdamW seul : on ne pourra pas attribuer un gain à Muon.
- La précision MLM n'est pas comparable à celle d'un BERT masqué à 15 % : la
  tâche est plus difficile à 30 %.
- MDETR lit la largeur du texte dans la configuration de BERT : il prendra
  directement des embeddings de 512 au lieu de 768.
