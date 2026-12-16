"""Outils du TP : charger les données et les modèles, appliquer une ablation,
prédire et afficher une matrice de confusion.

Les étudiants n'ont rien à modifier ici : ils écrivent seulement leur fonction
d'ablation dans le notebook.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from dataset import encode_sequence, collate_proteins, AMINO_ACIDS
from model import build_model

# Colonne à prédire pour chaque modèle
LABEL_COLUMN = {"tp1": "family_label", "tp2": "target_label"}


# ----------------------------------------------------------------------------
# 1. Données et modèles
# ----------------------------------------------------------------------------
def load_test(path="data/test.csv"):
    """Renvoie le jeu de test sous forme de DataFrame :
    id, sequence, length, family_label, target_label."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in ("motif_start",) if c in df.columns])
    df["length"] = df["sequence"].str.len()
    return df.reset_index(drop=True)


def load_model(task, models_dir="models"):
    """Renvoie (modèle en mode évaluation, liste des classes dans l'ordre des sorties)."""
    checkpoint = torch.load(f"{models_dir}/{task}_model.pt", map_location="cpu")
    model = build_model(checkpoint["task"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint["classes"]


# ----------------------------------------------------------------------------
# 2. Ablation : on remplace les séquences sans toucher à l'original
# ----------------------------------------------------------------------------
def apply_ablation(df, ablation):
    """Applique la fonction `ablation(liste_de_sequences) -> liste_de_sequences`.
    Renvoie une COPIE du DataFrame ; `df` n'est pas modifié."""
    new_sequences = list(ablation(df["sequence"].tolist()))
    if len(new_sequences) != len(df):
        raise ValueError(
            f"Votre ablation renvoie {len(new_sequences)} séquences, "
            f"il en faut {len(df)} (une par séquence d'entrée, dans le même ordre)."
        )
    out = df.copy()
    out["sequence"] = new_sequences
    out["length"] = out["sequence"].str.len()
    return out


def check_ablation(original, ablated):
    """Résume ce que l'ablation a changé : utile pour ne perturber qu'une seule chose à la fois."""
    a, b = original["sequence"].tolist(), ablated["sequence"].tolist()
    changed = np.mean([x != y for x, y in zip(a, b)])
    same_length = np.mean([len(x) == len(y) for x, y in zip(a, b)])
    same_composition = np.mean([sorted(x) == sorted(y) for x, y in zip(a, b)])
    invalid = sum(any(c not in AMINO_ACIDS for c in s) for s in b)
    empty = sum(len(s) == 0 for s in b)

    print("Bilan de l'ablation")
    print(f"  séquences modifiées        : {changed:.1%}")
    print(f"  longueur conservée         : {same_length:.1%}")
    print(f"  composition conservée      : {same_composition:.1%}")
    if invalid:
        print(f"  ATTENTION : {invalid} séquences contiennent des caractères hors des 20 acides "
              f"aminés ({AMINO_ACIDS}) ; le modèle les traite comme du vide.")
    if empty:
        print(f"  ATTENTION : {empty} séquences sont vides.")


# ----------------------------------------------------------------------------
# 3. Prédiction et matrice de confusion
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict(model, sequences, classes, batch_size=256):
    """Renvoie (étiquettes prédites, probabilités) pour une liste de séquences."""
    if any(len(s) == 0 for s in sequences):
        raise ValueError("Une séquence est vide : le modèle ne peut pas la traiter.")
    samples = [(encode_sequence(s), 0) for s in sequences]
    loader = DataLoader(samples, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_proteins)
    probabilities = []
    for x, lengths, _ in loader:
        probabilities.append(torch.softmax(model(x, lengths), dim=1))
    probabilities = torch.cat(probabilities).numpy()
    labels = [classes[i] for i in probabilities.argmax(axis=1)]
    return labels, probabilities


def confusion(y_true, y_pred, classes, title="", ax=None):
    """Affiche la matrice de confusion (lignes : vrai, colonnes : prédit). Renvoie (tableau, exactitude)."""
    table = pd.crosstab(pd.Series(list(y_true), name="vrai"),
                        pd.Series(list(y_pred), name="prédit"))
    table = table.reindex(index=classes, columns=classes, fill_value=0)
    accuracy = float(np.mean(np.array(y_true) == np.array(y_pred)))

    if ax is None:
        _, ax = plt.subplots(figsize=(3.6, 3.3))
    ax.imshow(table.values, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("prédit")
    ax.set_ylabel("vrai")
    ax.set_title(f"{title}\nexactitude = {accuracy:.3f}")
    threshold = table.values.max() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, int(table.values[i, j]), ha="center", va="center",
                    color="white" if table.values[i, j] > threshold else "black")
    return table, accuracy


def evaluate(model, classes, df, task, title="", ax=None):
    """Prédit sur df et affiche la matrice de confusion. Renvoie les étiquettes prédites."""
    predictions, _ = predict(model, df["sequence"].tolist(), classes)
    confusion(df[LABEL_COLUMN[task]].tolist(), predictions, classes, title, ax)
    return predictions


def compare(model, classes, df, task, ablation):
    """Applique l'ablation, compare avant/après (matrices de confusion et accord des prédictions).
    Renvoie (DataFrame ablaté, prédictions après ablation)."""
    ablated = apply_ablation(df, ablation)
    check_ablation(df, ablated)

    _, axes = plt.subplots(1, 2, figsize=(7.5, 3.4))
    before = evaluate(model, classes, df, task, "données originales", axes[0])
    after = evaluate(model, classes, ablated, task, "après ablation", axes[1])
    plt.tight_layout()
    plt.show()

    print(f"Prédictions identiques avant/après ablation : "
          f"{np.mean(np.array(before) == np.array(after)):.1%}")
    return ablated, after
