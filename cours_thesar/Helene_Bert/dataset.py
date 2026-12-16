import random
import torch
from torch.utils.data import Dataset

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}
PAD_IDX = 0


def encode_sequence(sequence):
    return torch.tensor(
        [AA_TO_IDX.get(aa, PAD_IDX) for aa in sequence],
        dtype=torch.long
    )


class ProteinDataset(Dataset):
    def __init__(self, dataframe, task):
        self.sequences = dataframe["sequence"].astype(str).tolist()

        column = "family_label" if task == "tp1" else "target_label"
        labels = dataframe[column].astype(str).tolist()

        self.classes = sorted(set(labels))
        self.label_to_idx = {
            label: i for i, label in enumerate(self.classes)
        }

        self.labels = [
            self.label_to_idx[label] for label in labels
        ]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return (
            encode_sequence(self.sequences[index]),
            self.labels[index]
        )


def collate_proteins(batch):
    sequences, labels = zip(*batch)

    lengths = torch.tensor(
        [len(seq) for seq in sequences],
        dtype=torch.long
    )

    max_length = max(lengths).item()

    x = torch.zeros(
        len(sequences), max_length, dtype=torch.long
    )

    for i, seq in enumerate(sequences):
        x[i, :len(seq)] = seq

    return x, lengths, torch.tensor(labels, dtype=torch.long)


def make_ablation(sequences, task, seed=1234):
    """
    TP1 : mélange les résidus de chaque séquence.
          Composition et longueur conservées.

    TP2 : génère une séquence aléatoire de même longueur.
          Longueur conservée, contenu détruit.
    """
    rng = random.Random(seed)
    result = []

    for sequence in sequences:
        residues = list(sequence)

        if task == "tp1":
            rng.shuffle(residues)

        elif task == "tp2":
            residues = [
                rng.choice(AMINO_ACIDS)
                for _ in range(len(sequence))
            ]

        result.append("".join(residues))

    return result
