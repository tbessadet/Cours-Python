import torch
import torch.nn as nn


import math
import torch
import torch.nn as nn


class MiniTransformer(nn.Module):
    def __init__(
        self,
        vocab_size=21,
        embedding_dim=8,
        num_heads=2,
        num_layers=1,
        ff_dim=16,
        num_classes=2
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size + 1,
            embedding_dim,
            padding_idx=0
        )

        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            batch_first=True,
            dropout=0.0,
            activation="gelu"
        )

        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_layers
        )

        self.classifier = nn.Linear(
            embedding_dim, num_classes
        )

    def positional_encoding(self, length, dim, device):
        position = torch.arange(
            length, device=device
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, dim, 2, device=device)
            * (-math.log(10000.0) / dim)
        )

        pe = torch.zeros(length, dim, device=device)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(
            position * div_term[:pe[:, 1::2].shape[1]]
        )

        return pe.unsqueeze(0)

    def forward(self, x, lengths):
        padding_mask = x == 0

        h = self.embedding(x)

        # Positional encoding activé
        h = h + self.positional_encoding(
            x.shape[1],
            h.shape[-1],
            h.device
        )

        h = self.encoder(
            h,
            src_key_padding_mask=padding_mask
        )

        valid = (~padding_mask).unsqueeze(-1).float()

        h = (h * valid).sum(dim=1)
        h = h / valid.sum(dim=1).clamp(min=1.0)

        return self.classifier(h)



class ProteinSumModel(nn.Module):

    def __init__(self, vocab_size=21, embedding_dim=16, num_classes=2):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.classifier = nn.Linear(
            embedding_dim,
            num_classes
        )

    def forward(self, x, lengths=None):

        h = self.embedding(x)

        # Somme des embeddings de toutes les positions
        h = h.sum(dim=1)

        return self.classifier(h)


class ProteinMLP(nn.Module):

    def __init__(self, num_classes=2):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes)
        )

    def forward(self, x, lengths=None):

        # Calcul de la longueur réelle (padding = 0)
        lengths = (x != 0).sum(dim=1).float()

        # Normalisation
        length_feature = (lengths / 250.0).unsqueeze(1)

        return self.classifier(length_feature)


def build_model(task):
    if task == "tp1":
        return MiniTransformer()

    if task == "tp2":
        return ProteinSumModel()

    raise ValueError(f"Tâche inconnue : {task}")
