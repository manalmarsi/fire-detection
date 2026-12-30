"""Les ecarts entre methodes sont-ils dus au hasard ?   python src/incertitude.py
On retire 1000 fois les images annotees au hasard, avec remise (bootstrap), et on
regarde entre quelles valeurs l'ecart se trouve dans 95 % des cas.
On tire des images entieres : les patches d'une meme image se ressemblent.
"""
import csv
import json

import numpy as np
from sklearn.metrics import average_precision_score

COMPARAISONS = [("VAE-WGAN, score spectral", "Regle sans IA"),
                ("VAE-WGAN, score spectral", "VAE seul, score spectral"),
                ("VAE-WGAN, score spectral", "VAE-WGAN, score simple")]

test = np.load("data/test.npz")
scores = np.load("results/scores_test.npz")
with open("results/reglages.json") as f:
    reglages = json.load(f)
annote = test["manuel"] >= 0
feu, fichier = test["manuel"][annote] == 1, test["fichier"][annote]
patches_de = [np.where(fichier == f)[0] for f in np.unique(fichier)]


def mesures(nom, ici):
    s = scores[nom][annote][ici]
    return np.array([(s[feu[ici]] > reglages[nom]["seuil_1pct"]).mean(), average_precision_score(feu[ici], s)])


scores = {nom: scores[nom] for nom in scores.files}    # charge une seule fois
hasard = np.random.default_rng(42)
tirages = [np.concatenate([patches_de[k] for k in hasard.integers(0, len(patches_de), len(patches_de))])
           for _ in range(1000)]
lignes = []
for a, b in COMPARAISONS:
    ecarts = np.array([mesures(a, t) - mesures(b, t) for t in tirages])
    tout = np.arange(len(feu))
    for k, mesure in enumerate(["rappel_1pct", "AUPRC"]):
        bas, haut = np.percentile(ecarts[:, k], [2.5, 97.5])
        lignes.append({"methode_a": a, "methode_b": b, "mesure": mesure,
                       "ecart": (mesures(a, tout) - mesures(b, tout))[k], "bas_95": bas, "haut_95": haut})
        print(a, "-", b, mesure, *(round(float(lignes[-1][c]), 3) for c in ("ecart", "bas_95", "haut_95")))
with open("results/incertitude.csv", "w", newline="") as f:
    w = csv.DictWriter(f, lignes[0].keys())
    w.writeheader()
    w.writerows(lignes)
