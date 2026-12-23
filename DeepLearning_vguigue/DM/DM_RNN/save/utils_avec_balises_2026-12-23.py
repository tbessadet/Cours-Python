import re
from collections import Counter

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
import numpy as np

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


class RNN(nn.Module):
    ## Ajout claude ## (début)
    def __init__(self, n_emb, d, n_out, attn=False, p_drop=0.3):
        super().__init__()
        self.drop = nn.Dropout(p_drop)   # actif en train(), coupé en eval()
    ## Ajout claude ## (fin)
        self.d = d
        self.W_in  = nn.Parameter(torch.randn(d, n_emb) * 0.1)
        self.W_h   = nn.Parameter(torch.randn(d, d) * 0.1)
        self.W_out = nn.Parameter(torch.randn(d, n_out) * 0.1)
        self.norm  = nn.LayerNorm(d)     # normalise h après le skip, à chaque pas de temps

        # Attention :
        self.attn = attn
        self.q = nn.Parameter(torch.randn(d) * 0.1)

    def forward(self, x, lenghts=None):  # x : (B, seq_len, E) ; lenghts (B,) longueurs réelles
        B, S, _ = x.size()
        ## Ajout claude ## (début)
        x = self.drop(x)                 # dropout sur les embeddings
        ## Ajout claude ## (fin)

        h = torch.zeros((B, self.d), device=x.device)   # état initial h0
        hs = []
        ## Ajout claude ## (début)
        # Projection de toute la séquence en une fois, puis unbind : même calcul, mais bien plus
        # rapide sur CPU que d'indexer x[:, k, :] à chaque pas (coûteux au backward)
        u = torch.einsum("bse,de->bsd", x, self.W_in)
        for u_k in u.unbind(dim=1):
            h = self.norm(                               # h = norm(h + tanh(...))
                h + torch.tanh(u_k + torch.einsum("bj,dj->bd", h, self.W_h))
            )
        ## Ajout claude ## (fin)
            hs.append(h.unsqueeze(1))        # (B, 1, d)
        h_seq = torch.concat(hs, dim=1)      # (B, S, d)

        if not self.attn:
            return h_seq, h                      # h_seq (B, seq_len, d) ; h : dernier état, (B, d)

        mask_len = torch.arange(S, device=x.device)[None, :] >= lenghts[:, None]
        if self.attn:
            return self.attention(h_seq, mask_len) # return un resume de la seq (B, d)

    def attention(self, h_seq, mask_len): # (B, S, d) ; (B, S)
        score = torch.matmul(h_seq, self.q) # (B, S)
        mask = score.masked_fill(mask_len, -torch.inf)
        poids = torch.softmax(mask, dim=1)
        # h_seq (B,S,d) et poids (B,S) et on veut attn (B, d) : 
            # pondération : multiplier chaque h_i (B,1,d) par sa valeur (B,1)
            # sommer sur les S pour obtenir le (B, d)
        return (h_seq * poids.unsqueeze(-1)).sum(1) # (B, d) : vecteur resumé pour chaque sequence

    def predict(self, h):
        ## Ajout claude ## (début)
        h = self.drop(h)                 # dropout sur le résumé, avant la classification
        ## Ajout claude ## (fin)
        return torch.einsum("bd,dn->bn", h, self.W_out)


class LSTM(nn.Module):
    ## Ajout claude ## (début)
    def __init__(self, n_emb, d, n_out, attn=False, p_drop=0.3):
        super().__init__()
        self.drop = nn.Dropout(p_drop)
    ## Ajout claude ## (fin)
        self.d = d

        # Portes empilées : 0 = oubli, 1 = entrée, 2 = sortie, 3 = candidat
        self.W = nn.Parameter(torch.randn(4, d, n_emb) * 0.1)
        self.U = nn.Parameter(torch.randn(4, d, d) * 0.1)
        self.b = nn.Parameter(torch.zeros(4, d))
        self.b.data[0] = 1.
        self.W_out = nn.Parameter(torch.randn(d, n_out) * 0.1)

        # Attention 
        self.attn = attn
        self.q = nn.Parameter(torch.randn(d) * 0.1)

    def forward(self, x, lenghts=None):
        B, S, _ = x.size()
        ## Ajout claude ## (début)
        x = self.drop(x)
        ## Ajout claude ## (fin)

        h = torch.zeros((B, self.d), device=x.device) # état initial h0
        c = torch.zeros((B, self.d), device=x.device) # mémoire initiale c0
        hs = []
        ## Ajout claude ## (début)
        # Partie qui dépend de x calculée en une fois pour toute la séquence : (S, 4, B, d)
        u = torch.einsum("gde,bse->sgbd", self.W, x) + self.b[:, None, :]
        for u_k in u.unbind(dim=0):
            pre = u_k + torch.einsum("gdj, bj->gbd", self.U, h)
        ## Ajout claude ## (fin)
            f = torch.sigmoid(pre[0])
            i = torch.sigmoid(pre[1])
            o = torch.sigmoid(pre[2])
            g = torch.tanh(pre[3])
            c = f * c + i * g # maj mémoire
            h = o * torch.tanh(c) # h suivant : nouvel état
            hs.append(h.unsqueeze(1))
        h_seq = torch.concat(hs, dim=1) # (B, S, d)

        if not self.attn:
            return h_seq, h

        mask_len = torch.arange(S, device=x.device)[None, :] >= lenghts[:, None]
        return self.attention(h_seq, mask_len)

    def attention(self, h_seq, mask_len):
        score = torch.matmul(h_seq, self.q)
        mask = score.masked_fill(mask_len, -torch.inf)
        poids = torch.softmax(mask, dim=1)
        return (h_seq * poids.unsqueeze(-1)).sum(1)

    def predict(self, h):
        ## Ajout claude ## (début)
        h = self.drop(h)
        ## Ajout claude ## (fin)
        return torch.einsum("bd,dn->bn", h, self.W_out)

class MiniTransformer(nn.Module):
    ## Ajout claude ## (début)
    def __init__(self, n_emb, d, n_out, attn=False, cls=False, n_heads=4, n_layers=2, p_drop=0.1):
        super().__init__()
        self.drop = nn.Dropout(p_drop)
    ## Ajout claude ## (fin)
        self.d = d
        self.proj = nn.Linear(n_emb, d)
        couche = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=4 * d,
        ## Ajout claude ## (début)
                                            dropout=p_drop, batch_first=True)
        ## Ajout claude ## (fin)
        self.encoder = nn.TransformerEncoder(couche, n_layers, enable_nested_tensor=False)
        self.W_out = nn.Parameter(torch.randn(d, n_out) * 0.1)

        # Token CLS appris : (1, 1, d)
        self.cls = cls
        self.cls_token = nn.Parameter(torch.randn(1, 1, d) * 0.1)

        # Attention (pooling)
        self.attn = attn
        self.q = nn.Parameter(torch.randn(d) * 0.1)

    def positions(self, S, device):
        pos = torch.arange(S, device=device)[:, None]
        i = torch.arange(0, self.d, 2, device=device)[None, :]
        angle = pos / (10000 ** (i / self.d))
        pe = torch.zeros(S, self.d, device=device)
        pe[:, 0::2] = torch.sin(angle)
        pe[:, 1::2] = torch.cos(angle)
        return pe

    def forward(self, x, lenghts=None):  # x : (B, S, E) ; lenghts (B,)
        B, S, _ = x.size()
        mask_len = None if lenghts is None else torch.arange(S, device=x.device)[None, :] >= lenghts[:, None]

        ## Ajout claude ## (début)
        x = self.drop(x)
        ## Ajout claude ## (fin)
        z = self.proj(x)                                           # (B, S, d)
        if self.cls:
            z = torch.cat([self.cls_token.expand(B, -1, -1), z], dim=1)   # (B, S+1, d)
            if mask_len is not None:   # le CLS n'est jamais masqué
                mask_len = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), mask_len], dim=1)

        z = z + self.positions(z.size(1), x.device)
        h_seq = self.encoder(z, src_key_padding_mask=mask_len)

        if self.cls:
            return h_seq[:, 0]                                     # (B, d) : état du CLS

        if self.attn:
            return self.attention(h_seq, mask_len)                 # (B, d)

        if mask_len is None:
            h = h_seq.mean(1)
        else:
            h = (h_seq * (~mask_len).unsqueeze(-1)).sum(1) / lenghts[:, None]
        return h_seq, h                                            # (B, S, d), (B, d)

    def attention(self, h_seq, mask_len):
        score = torch.matmul(h_seq, self.q)
        mask = score.masked_fill(mask_len, -torch.inf)
        poids = torch.softmax(mask, dim=1)
        return (h_seq * poids.unsqueeze(-1)).sum(1)

    def predict(self, h):
        ## Ajout claude ## (début)
        h = self.drop(h)
        ## Ajout claude ## (fin)
        return torch.einsum("bd,dn->bn", h, self.W_out)