# Encodeur de texte BERT

`BERT` ([bert.py](bert.py)) est un encodeur bidirectionnel entraîné par masked
language modeling, puis gelé pour encoder les questions du modèle MDETR
([src/models/mdetr](../mdetr)). Par défaut : 8 couches, 8 têtes, dimension 768
et contexte de 256 tokens. Les blocs pré-normalisés réutilisent
`src/models/blocks.py`, avec un feedforward SwiGLU sans biais. Il part de poids
aléatoires ; aucun poids préentraîné n'est téléchargé.

Le tokenizer ([tokenizer.py](tokenizer.py)) réutilise le BPE GPT-2 de tiktoken
(50 257 tokens). BERT y ajoute deux tokens, `[MASK]` (50257) et `[PAD]` (50258),
et arrondit la table d'embeddings à 50 304 entrées.

## Préparer les données

```bash
.venv/bin/python -m src.prepare_fineweb_edu --output-dir data/language
.venv/bin/python -m src.prepare_fineweb_edu --output-dir data/language_extra \
  --skip-documents 1870297 --val-tokens 0
```

Le script télécharge un à un les fichiers Parquet du sous-ensemble officiel
`sample-10BT` de FineWeb-Edu, les tokenise puis les supprime. La première
commande produit 1 921 152 000 tokens d'entraînement et 10 000 000 tokens de
validation (documents distincts) ; la seconde ajoute 1 921 152 000 tokens
d'entraînement en sautant les documents déjà utilisés (champ `documents` du
premier manifeste). Les shards `train_*.npy` / `val_*.npy` contiennent au plus
100 millions de tokens uint16. Attendre le statut `complete` du manifeste
avant d'entraîner ; une tokenisation interrompue ne reprend pas.

`MultiRootLoader` ([data.py](data.py)) lit les shards de plusieurs dossiers dans
l'ordre, par fenêtres contiguës de `batch_size * block_size` tokens, et sauve sa
position pour une reprise exacte.

## Entraîner

```bash
.venv/bin/python -m src.train_bert --out-dir runs/bert --compile
```

Par défaut, une passe sur `data/language` puis `data/language_extra`
(3,84 milliards de tokens, 65 536 tokens par pas, soit 58 629 pas), validation
sur `data/language/val_*.npy`. 15 % des tokens sont choisis (jamais
`<|endoftext|>`) : 80 % deviennent `[MASK]`, 10 % un token aléatoire, 10 % restent
inchangés. Après `--max-seconds` ou sur SIGUSR1/SIGTERM, le script écrit
`last.pt` et sort avec le code 75 ; la même commande reprend exactement. À la fin,
il écrit `bert_final.pt` (poids et configuration) et supprime `last.pt`.

Sur Bentley, depuis la racine du projet :
`bash scripts/submit_bert_bentley.sh NOM [options de train_bert]`. Le code est figé
dans le dossier du run et chaque allocation de deux heures se resoumet à la
prochaine fenêtre autorisée (12 allocations au plus).

Test CPU : `python -m scripts.check_bert`.

## Encoder des questions

```python
from src.models.language import BERT
from src.models.language.bert import pad_batch
from src.models.language.tokenizer import Tokenizer

bert = BERT.from_checkpoint('runs/bert/bert_final.pt', device='cuda')
tokenizer = Tokenizer()
idx, mask = pad_batch([tokenizer.encode(q) for q in questions], device='cuda')
hidden = bert.encode(idx, mask)  # (N, L, 768)
```
