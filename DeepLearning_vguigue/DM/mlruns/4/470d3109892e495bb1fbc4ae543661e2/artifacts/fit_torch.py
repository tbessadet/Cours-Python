import copy
import inspect
import pathlib
import time

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch import nn
from tqdm.auto import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ## Ajout claude ## début : cudnn choisit les convolutions les plus rapides pour les tailles fixes du notebook
torch.backends.cudnn.benchmark = True
# ## Ajout claude ## fin

# ## Ajout claude ## début : checkpoints (sauvegarde des meilleurs poids en .pt local + artefact MLflow, et rechargement)
CKPT_DIR = pathlib.Path("data/checkpoints")

def _etat(model):
    '''nn.Module -> state_dict ; modèle maison (pas un nn.Module, ex. CNN_scratch) -> liste de ses tenseurs de paramètres'''
    if isinstance(model, nn.Module):
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return [p.detach().cpu() for p in model.parameters()]
