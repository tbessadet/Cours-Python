import torch, tifffile, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split

def data_load():
    '''Importation des données EuroSAT_MS, normalisation, split train/test stratifié (80%/20%)'''
    # ======================
    # CONFIGURATION MATÉRIEL
    # ======================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} (VRAM: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.1f} Go)" if device.type == "cuda" else f"Device: {device}")

    # ======================
    # DATASET EUROSAT_MS
    # ======================
    class EuroSATMSDataset:
        def __init__(self, root_dir="data/EuroSAT_MS"):
            self.root_dir = root_dir
            self.samples = []
            self.class_to_idx = {}

            # Cas 1: Structure avec sous-dossiers par classe
            subdirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
            if subdirs:
                self.classes = sorted(subdirs)
                self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
                for cls in self.classes:
                    cls_dir = os.path.join(root_dir, cls)
                    for fname in sorted(os.listdir(cls_dir)):
                        if fname.endswith('.tif'):
                            self.samples.append((os.path.join(cls_dir, fname), self.class_to_idx[cls]))
            # Cas 2: Tout dans un dossier, classe dans le nom (AnnualCrop_1.tif)
            else:
                all_files = [f for f in os.listdir(root_dir) if f.endswith('.tif')]
                self.classes = sorted({f.split('_')[0] for f in all_files})
                self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
                for fname in sorted(all_files):
                    cls = fname.split('_')[0]
                    self.samples.append((os.path.join(root_dir, fname), self.class_to_idx[cls]))

            if not self.samples:
                raise ValueError(f"Aucun fichier .tif trouvé dans {root_dir}")

    # ======================
    # CHARGEMENT OPTIMISÉ (16 threads pour Ryzen 7 7800X3D)
    # ======================
    def load_tif(path):
        """Charge une image TIFF et la convertit en tenseur (C, H, W) float32"""
        img = tifffile.imread(path) # (64, 64, 13)
        img = img.transpose(2,0,1)
        return torch.from_numpy(img.astype(np.float32))

    # Initialisation
    dataset = EuroSATMSDataset()
    file_paths = [s[0] for s in dataset.samples]
    labels = [s[1] for s in dataset.samples]
    classes_ms = dataset.classes

    print(f"\nChargement de {len(file_paths)} images avec {os.cpu_count()} threads (Ryzen 7 7800X3D)...")

    # Chargement PARALLÈLE (utilise tous les threads CPU)
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
        X_ms = torch.stack(list(tqdm(executor.map(load_tif, file_paths), total=len(file_paths), desc="Chargement MS")))


    y_ms = torch.tensor(labels, dtype=torch.long)
    ram_used = X_ms.element_size() * X_ms.nelement() / 1024**3
    print(f"X_ms shape: {X_ms.shape} | RAM utilisée: {ram_used:.1f} Go / 32 Go")

    # ======================
    # SPLIT STRATIFIÉ Train/Test (80% / 20%)
    # ======================
    idx = np.arange(len(y_ms))
    idx_train, idx_test = train_test_split(idx, test_size=0.2, random_state=42, stratify=y_ms.numpy())

    X1_brut = X_ms[idx_train[0]].clone()    # on garde une image pour l'afficher
    X_ms = X_ms.div_(65535.)  # uint16 -> [0, 1]
    idx_train, idx_test = (torch.tensor(i) for i in (idx_train, idx_test))

    # ======================
    # CRÉATION DES SPLITS FINAUX
    # ======================
    X_train_ms, y_train_ms = X_ms[idx_train], y_ms[idx_train]
    X_test_ms,  y_test_ms  = X_ms[idx_test],  y_ms[idx_test]
    del X_ms, y_ms  # Libération mémoire

    # ======================
    # AFFICHAGE FINAL
    # ======================
    print("\n=== EuroSAT_MS Chargé ===")
    print(f"X_train_ms: {X_train_ms.shape} (device: {X_train_ms.device})")
    print(f"X_test_ms:  {X_test_ms.shape} (device: {X_test_ms.device})")
    print(f"Classes:    {classes_ms}")
    print(f"Total RAM utilisée: ~{ram_used * 1.3:.1f} Go (32 Go disponibles)")

    base = torch.cuda.memory_allocated()      # images seules
    print(round(base * 1e-9,2), "Go chargés")

    return (X_train_ms, y_train_ms), (X_test_ms, y_test_ms), classes_ms, X1_brut