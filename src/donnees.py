"""Prepare les patches 64x64 a partir des images 512x512.   python src/donnees.py
Cree data/train.npy (sans feu), data/val.npz et data/test.npz (avec et sans feu).
"""
import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, label

DOSSIER = "data/raw/California_S2_Active_Fire_Dataset_v1.0"
TAILLE = 64
MARGE = 8                 # en train, on s'eloigne d'au moins 8 pixels d'un feu
PATCHES_PAR_IMAGE = 8     # en train, 8 patches tires au hasard par image (calcul plus court)


def lire(chemin):
    return np.array(Image.open(chemin))


def taille_des_foyers(masque):
    """Remplace chaque pixel de feu par la taille (en pixels) de son foyer."""
    numeros, _ = label(masque == 1, structure=np.ones((3, 3)))   # pixels qui se touchent = 1 foyer
    tailles = np.bincount(numeros.ravel())
    tailles[0] = 0                                               # le fond n'est pas un foyer
    return tailles[numeros]


def decouper(ligne, partition):
    """Decoupe une image en 64 patches et renvoie la liste des patches gardes."""
    nom = ligne["file_name"]
    image, masque = lire(f"{DOSSIER}/images/{nom}"), lire(f"{DOSSIER}/masks/{nom}")
    chemin_manuel = f"{DOSSIER}/analyst_review/hand_masks/{nom}"
    manuel = lire(chemin_manuel) if os.path.exists(chemin_manuel) else None
    foyers = taille_des_foyers(masque)
    pres_du_feu = binary_dilation(masque == 1, iterations=MARGE)

    patches = []
    for i in range(0, 512, TAILLE):
        for j in range(0, 512, TAILLE):
            zone = np.s_[i:i + TAILLE, j:j + TAILLE]
            if (masque[zone] == 255).any():                       # absence de donnees : on retire
                continue
            if partition == "train" and pres_du_feu[zone].any():  # train : jamais de feu
                continue
            patches.append({
                "images": image[zone],
                "taille_foyer": foyers[zone].max(),               # 0 = pas de feu
                "manuel": -1 if manuel is None else int((manuel[zone] == 1).any()),  # -1 = non annote
                "incendie": ligne["fire"], "fichier": nom, "i": i, "j": j})
    return patches


def preparer(partition):
    with open(f"{DOSSIER}/partitions.csv") as f:
        incendies = {l["fire"] for l in csv.DictReader(f) if l["split"] == partition}
    with open(f"{DOSSIER}/summary.csv") as f:
        lignes = [l for l in csv.DictReader(f) if l["fire"] in incendies]

    hasard = np.random.default_rng(42)
    gardes = []
    with ThreadPoolExecutor(4) as pool:        # 4 images lues en meme temps
        for patches in pool.map(lambda l: decouper(l, partition), lignes):
            if partition == "train" and len(patches) > PATCHES_PAR_IMAGE:
                patches = [patches[k] for k in hasard.choice(len(patches), PATCHES_PAR_IMAGE, replace=False)]
            gardes += [{**p, "images": p["images"].copy()} for p in patches]

    tableau = {cle: np.array([p[cle] for p in gardes]) for cle in gardes[0]}
    if partition == "train":
        assert tableau["taille_foyer"].max() == 0, "du feu dans l'entrainement !"
        np.save("data/train.npy", tableau["images"])
    else:
        np.savez(f"data/{partition}.npz", **tableau)
    return {"partition": partition, "incendies": len(incendies), "images": len(lignes),
            "patches": len(gardes), "patches_avec_feu": int((tableau["taille_foyer"] > 0).sum()),
            "patches_annotes_main": int((tableau["manuel"] >= 0).sum()),
            "dont_feu_main": int((tableau["manuel"] == 1).sum())}


if __name__ == "__main__":
    effectifs = [preparer(p) for p in ("train", "val", "test")]
    with open("results/effectifs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, effectifs[0].keys())
        w.writeheader()
        w.writerows(effectifs)
    for e in effectifs:
        print(e)
