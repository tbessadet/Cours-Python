import torch
from torch import nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ## Ajout claude ## début : dropout paramétrable
def CNN_torch(C, dropout=0.3):
# ## Ajout claude ## fin
    r, mp = nn.ReLU(), nn.MaxPool2d(2, 2)
    return nn.Sequential(                                                                          # (B, C, H, W) = (B, 3, 64, 64)
        nn.Conv2d(C, 32, 3, padding='same'), r, mp,                                                # (B, 32, 32, 32)
        nn.Conv2d(32, 64, 3, padding='same'), r, nn.Conv2d(64, 64, 3, padding='same'), r, mp,      # (B, 64, 16, 16)
        nn.Conv2d(64, 128, 3, padding='same'), r, nn.Conv2d(128, 128, 3, padding='same'), r, mp,   # (B, 128, 8, 8)
        nn.Conv2d(128, 256, 3, padding='same'), r, mp,                                             # (B, 256, 4, 4)
        nn.Dropout(dropout),
        nn.Flatten(), nn.Linear(256 * 4 * 4, 128), r, nn.Dropout(dropout), nn.Linear(128, 10),         # 4096 -> 128 -> 10
    ).to(device)