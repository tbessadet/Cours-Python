import torch
from torch import nn
import numpy as np

def bloc_enc(c_in, c_out):              # divise la taille par 2
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.GroupNorm(8, c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )

def bloc_dec(c_in, c_out):              # multiplie la taille par 2
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.GroupNorm(8, c_out),
        nn.ReLU(),
    )