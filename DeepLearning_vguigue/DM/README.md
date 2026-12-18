# Classification EuroSAT_MS : CNN, ResNet18 et L-TAE spectral

Notebook : `DM_CNN_clean.ipynb`. Ce fichier décrit le fonctionnement du code et les choix de modèles, pas les résultats.

## Organisation

| Fichier | Contenu |
|---|---|
| `DM_CNN_clean.ipynb` | Notebook principal (parties 1 à 7) |
| `data/data_load.py` | Chargement des GeoTIFF, split train / test |
| `models/CNN_scratch.py` | CNN « fait maison » + outils de saillance / Grad-CAM |
| `models/CNN_Pytorch.py` | CNN équivalent en `nn.Sequential` |
| `models/Transformers_LTAE_like.py` | L-TAE spectral (`SpectralLTAE`) |
| `models/training.py` | Entraînement PyTorch, métriques, MLflow, checkpoints |
| `mlflow.db`, `mlruns/` | Suivi des expériences |
| `data/checkpoints/` | Meilleurs poids de chaque run |

## Ce qui se passe dans le notebook

1. **Données** : 27 000 images 64×64 à 13 bandes Sentinel-2, 10 classes, divisées par 65535. Split stratifié 80 % train / 20 % test (le test n'est touché qu'en partie 6). `preparer()` redécoupe le train en train / validation et normalise **par bande** avec la moyenne et l'écart-type du train seul. Tout est chargé sur le GPU (CPU en secours).
2. **Modèles** : pour chaque modèle, `recherche()` lance un dictionnaire de configurations (lr, momentum, decay, augmentation, dropout, batch_size…) sur un split 80/20 du train. La meilleure configuration est choisie sur le **F1 macro de validation**. Les runs sont suivis dans MLflow (`EuroSAT_MS unitaire`).
3. **Comparaison** : cross-validation stratifiée à 3 folds des 5 modèles avec leurs meilleurs hyperparamètres (`EuroSAT_MS Cross_Validation`). Courbes, barres, stats par classe et matrices de confusion sont relues depuis MLflow.
4. **Taille du jeu d'entraînement** : 100 / 50 / 10 / 1 % du train de chaque fold (sous-échantillon stratifié), 2 folds, sans momentum / decay / augmentation. Puis, à 1 %, ajout une à une de ces techniques et de plus d'epochs.
5. **Probing** : sondes linéaires sur les activations de couches intermédiaires.
6. **Interprétabilité** : saillance, Grad-CAM et attention du L-TAE.

### Entraînement commun

- **Perte et critère d'arrêt** : cross-entropy, early stopping sur la loss de validation (`patience`, `eps = 1e-4`), restauration des meilleurs poids.
- **Optimiseur** : SGD, avec momentum, décroissance exponentielle du lr (`lr × lr_decay^epoch`) et augmentation en option. L'augmentation tire au hasard, pour chaque image, une des 8 symétries du carré (4 rotations de 90° × retournement).
- **Données sur GPU** : pas de `DataLoader`, une permutation aléatoire indexe directement les tenseurs ; le dernier batch incomplet est ignoré.
- **PyTorch** (`fit_torch`) : calcul en bf16 et `channels_last` sur GPU uniquement.
- **MLflow** (`mlflow_load`) : enregistre hyperparamètres, métriques (loss, OA, F1 macro, ROC AUC, average precision, temps), matrice de confusion et stats par classe.
- **Checkpoints** : si le checkpoint existe, il est rechargé à la place d'un nouvel entraînement. Il contient les poids, la courbe d'apprentissage et la `mean` / `std` de normalisation.

## Les modèles et leur rôle

| Modèle | Idée | Rôle |
|---|---|---|
| **CNN_scratch** | Couches, optimiseur et boucle d'entraînement codés à la main | Baseline maîtrisée à 100 % |
| **CNN_PyTorch** | Architecture proche, avec les modules PyTorch | Comparer les implémentations |
| **ResNet18_freeze** | Poids ImageNet gelés, entrée et `fc` réentraînées | Transfert sans fine-tuning |
| **ResNet18_FineTune** | Même architecture, init aléatoire, tout entraîné | Comparer avec le modèle gelé |
| **L-TAE_canal** | CNN par bande + attention sur l'axe spectral | Exploiter la structure spectrale des 13 bandes |
| **L-TAE_band** | Variante à CNN partagé entre les bandes | Variante (une seule config testée) |

### CNN_scratch
Convolutions 3×3 en padding `same` (`unfold` + `einsum`), ReLU, max-pooling. Entrée 13×64×64 : Conv 16 → Conv 32 → Pool, Conv 64 ×2 → Pool, Conv 128 ×2 → Pool, Conv 256 → Pool (4×4), Dropout, puis Dense 128 → Dense 10. Pas de BatchNorm, initialisation `randn / √fan_in`, ≈ 1,10 M paramètres. Les classes ne sont pas des `nn.Module` : `Modele` gère sa propre passe avant, ses paramètres et son mode train / eval.

### CNN_PyTorch
Même schéma écrit avec `nn.Conv2d`, `nn.MaxPool2d`, `nn.Dropout`, `nn.Linear`. Différences : un seul conv de 32 filtres dans le bloc 1 et un Dropout de plus après la Dense cachée. Initialisation par défaut de PyTorch.

### ResNet18
`conv1` est remplacée par deux convolutions (13 → 32 en 5×5, puis 32 → 64 en 7×7 stride 2) pour accepter 13 bandes, et `fc` par `Linear(512, 10)`. Ces nouvelles couches sont toujours entraînables.
- **Gelé** : `requires_grad = False` sur les poids ImageNet, avant le remplacement de `conv1` et `fc`. Les BatchNorm sont mises en mode `eval` à chaque epoch pour que leurs moyennes mobiles ne changent pas.
- **FineTune** : `weights=None`, donc entraînement complet depuis une initialisation aléatoire.

### L-TAE spectral
Adaptation du L-TAE (Garnot & Landrieu, doi 10.1007/978-3-030-65742-0_12), où l'axe temporel devient l'axe spectral.
1. **Encodeur** : (B, 13, 64, 64) → (B, 13, n). Chaque bande passe dans un CNN à 1 canal d'entrée (3 blocs conv / BN / ReLU de 32, 64, n filtres, MaxPool, puis moyenne globale). `BandEncoder` partage un seul CNN entre les bandes (les bandes sont placées dans la dimension batch). `CanalEncoder` utilise un CNN par bande, avec des convolutions groupées (`groups = 13`).
2. **L-TAE** : LayerNorm, ajout de l'encodage de position, puis attention. Chaque tête a une **requête apprise** (`Q`, taille `d_k`) ; les clés viennent d'une couche linéaire, le softmax porte sur les 13 bandes. Les valeurs sont les `n_head` morceaux de l'embedding, concaténés après pondération.
3. **Encodage de position** : sinusoïdal (comme dans les Transformers), avec pour « position » la longueur d'onde de la bande divisée par 10 (443 à 2190 nm → 44 à 219, même ordre de grandeur que les jours de l'année du L-TAE d'origine) et `T = 1000`.
4. **Tête** : Linear(n, 128) → BatchNorm → ReLU → Dropout → Linear(128, 10).

## Probing

**Idée** : où, dans le réseau, l'information sur la classe est-elle linéairement lisible ? On fige le réseau, on lit les activations et on entraîne un classifieur linéaire par-dessus.

**Implémentation** (`extraire`, `sonde`, `sonder`) :
1. **Extraction** : réseau en `eval`, sous `torch.no_grad()`. Un *forward hook* (`register_forward_hook`) est posé sur chaque couche à sonder ; il stocke la sortie du batch. Les hooks sont retirés dans un `finally`. Chaque carte `(C, H, W)` est réduite par moyenne globale en un vecteur de taille `C`.
2. **Couches sondées** :
   - CNN_PyTorch : dernière conv de chaque bloc + Linear cachée.
   - ResNet18 : `conv1`, `layer1` à `layer4`.
   - L-TAE : encodeur (moyenné sur les bandes), L-TAE, couche cachée de la tête.
   - CNN_scratch : pas de hooks (pas un `nn.Module`), on applique les couches de `model.features` une à une et on garde la sortie après chaque `Pool`, puis la Dense cachée.
   - Toujours un point « entrée » : moyenne de chaque bande, sans réseau.
3. **Sonde** : features standardisées avec les statistiques du train, une couche `nn.Linear(d, 10)`, cross-entropy, Adam (lr 0.05, weight decay 1e-3), 300 pas en full-batch. Entraînée sur le train, accuracy mesurée sur la validation.
4. **Références** : le même réseau **non entraîné** (même graine, donc mêmes poids initiaux) isole l'apport de l'entraînement.
5. **Évolution** : `snapshots` de `fit` enregistre les meilleurs poids à la fin des epochs voulues (1, 5, 10) d'une seule run, puis chaque snapshot est sondé. La sonde est toujours entraînée sur 100 % du train.
6. **Sonde par bande** (L-TAE) : même sonde appliquée à l'embedding de chaque bande (sortie de l'encodeur), comparée aux pixels bruts de la bande (moyennés en 8×8).

## Saillance, Grad-CAM, attention

Toutes les cartes sont calculées pour la **classe prédite** et superposées à l'image RGB (B4, B3, B2) du jeu de test. Les mêmes images sont utilisées pour tous les modèles : une image par classe bien classée, et les confusions les plus fréquentes parmi les images ratées par au moins 2 modèles.

- **Saillance** : `x.requires_grad_()`, forward, gradient du logit de la classe par rapport à l'entrée (`torch.autograd.grad`). La carte est la valeur absolue du gradient, avec le maximum pris sur les 13 bandes → (64, 64).
- **Grad-CAM** :
  1. forward en gardant les cartes `A` (K, h, w) d'une couche convolutive (un hook pour les `nn.Module`, une boucle sur `features` pour le CNN maison) ;
  2. gradient du logit de la classe par rapport à `A` ;
  3. poids de chaque filtre = moyenne spatiale du gradient ;
  4. carte = `ReLU(Σ_k poids_k × A_k)`, puis interpolation bilinéaire en 64×64 et normalisation dans [0, 1].
  - Couches utilisées : dernière couche de features du CNN_scratch (4×4), dernière conv du CNN_PyTorch (8×8), `layer1` (16×16) et `layer4` (2×2) du ResNet18. Comparer `layer1` et `layer4` montre l'effet de la profondeur sur la résolution de la carte.
- **Attention du L-TAE** : pas de gradient, on lit directement les poids d'attention du softmax sur les 13 bandes (`return_attn=True`). Moyenne sur les têtes, affichée pour une image puis moyennée par classe. Elle indique quelles longueurs d'onde le modèle utilise, l'équivalent spectral d'un CAM.
