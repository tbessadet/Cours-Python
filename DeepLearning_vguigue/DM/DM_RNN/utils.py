import re
from collections import Counter

import torch
from torch.nn.utils.rnn import pad_sequence

PAD = "<pad>"
UNK = "<unk>"


def tokenize(texte):
    '''
    Tokenizer basique : Minuscule, puis separation des mots et ponctuation
    '''
    texte = texte.lower()
    for signe in ".,!?;:":
        texte = texte.replace(signe, f" {signe} ")
    return texte.split()


class Tokenizer:
    def __init__(self, max_vocab=10000):
        self.max_vocab = max_vocab
        self.mot_vers_id = {}
        self.id_vers_mot = []

    def fit(self, textes_train):
        # Vocabulaire construit UNIQUEMENT sur le jeu d'entraînement
        compteur = Counter()
        for texte in textes_train:
            compteur.update(tokenize(texte))

        self.id_vers_mot = [PAD, UNK]
        for mot, _ in compteur.most_common(self.max_vocab - 2):
            self.id_vers_mot.append(mot)
        self.mot_vers_id = {mot: i for i, mot in enumerate(self.id_vers_mot)}
        return self

    def encode(self, texte):
        id_unk = self.mot_vers_id[UNK]
        return [self.mot_vers_id.get(mot, id_unk) for mot in tokenize(texte)]

    def encode_batch(self, textes):
        # Une séquence d'indices par texte, puis remplissage à la même longueur
        sequences = [torch.tensor(self.encode(t), dtype=torch.long) for t in textes]
        return pad_sequence(sequences, batch_first=True,
                            padding_value=self.mot_vers_id[PAD])

    def __len__(self):
        return len(self.id_vers_mot)


