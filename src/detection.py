"""Transforme l'erreur de reconstruction en alerte feu.
    python src/detection.py reglage   -> choisit alpha, k et le seuil sur la VALIDATION
    python src/detection.py test      -> applique ces reglages au TEST (une seule fois)
"""
import csv
import json
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from entrainement import en_tenseur
from modele import VAE

ALPHAS = [0, 0.5, 1, 1.5]
KS = [1, 4, 20, 41]                 # nombre de pixels gardes (sur 4096)
ECHELLE_B12, ECHELLE_B8A = 0.60, 0.45   # remet les deux bandes a la meme echelle

# Chaque methode = (modele utilise, type de score)
METHODES = {
    "Regle sans IA": (None, "spectral"),
    "VAE seul, score simple": ("vae_suite", "simple"),
    "VAE seul, score spectral": ("vae_suite", "spectral"),
    "VAE-WGAN, score simple": ("wgan", "simple"),
    "VAE-WGAN, score spectral": ("wgan", "spectral"),
}


# ---------- 1. Les scores ----------
def carte_simple(x, x_rec):
    """Erreur moyenne sur les 3 bandes : 'est-ce inhabituel ?'"""
    return (x - x_rec).abs().mean(dim=1)


def carte_spectrale(x, x_rec, alpha):
    """B12 plus brillant que prevu, mais pas B8A : 'est-ce que ca ressemble a un feu ?'"""
    ecart_b12 = (x[:, 0] - x_rec[:, 0]) * ECHELLE_B12
    ecart_b8a = (x[:, 2] - x_rec[:, 2]) * ECHELLE_B8A
    return (ecart_b12 - alpha * ecart_b8a.clamp(min=0)).clamp(min=0)


def moyenne_top_k(carte, k):
    """Moyenne des k pixels les plus anormaux : un seul nombre par patch."""
    return carte.flatten(1).topk(k, dim=1).values.mean(dim=1)


def charger_vae(nom):
    vae = VAE()
    vae.load_state_dict(torch.load(f"models/{nom}.pt", map_location="cpu"))
    return vae.eval()


@torch.no_grad()
def calculer_scores(images, modele, type_score, reglages):
    """Renvoie {(alpha, k): scores de tous les patches}."""
    vae = charger_vae(modele) if modele else None
    scores = {r: [] for r in reglages}
    for debut in range(0, len(images), 256):
        x = en_tenseur(images[debut:debut + 256]).cpu()
        x_rec = vae(x)[0] if vae else torch.zeros_like(x)   # sans IA : on compare a une image noire
        for alpha, k in reglages:
            carte = carte_simple(x, x_rec) if type_score == "simple" else carte_spectrale(x, x_rec, alpha)
            scores[(alpha, k)].append(moyenne_top_k(carte, k))
    return {r: torch.cat(s).numpy() for r, s in scores.items()}


# ---------- 2. Le reglage, sur la validation ----------
def seuil(scores_normaux, fausses_alertes):
    """Seuil depasse par 1 % (ou 0,1 %) des patches normaux."""
    return float(np.quantile(scores_normaux, 1 - fausses_alertes))


def regler():
    val = np.load("data/val.npz")
    images, feu = val["images"], val["taille_foyer"] > 0
    choix = {}
    for nom, (modele, type_score) in METHODES.items():
        alphas = [0] if type_score == "simple" else ALPHAS     # alpha n'existe pas dans le score simple
        tous = calculer_scores(images, modele, type_score, [(a, k) for a in alphas for k in KS])

        def rappel(r):
            return (tous[r][feu] > seuil(tous[r][~feu], 0.01)).mean()

        meilleur = max(tous, key=rappel)
        s = tous[meilleur]
        choix[nom] = {"alpha": meilleur[0], "k": meilleur[1],
                      "seuil_1pct": seuil(s[~feu], 0.01), "seuil_01pct": seuil(s[~feu], 0.001),
                      "rappel_validation": float(rappel(meilleur))}
        print(nom, choix[nom], flush=True)
    with open("results/reglages.json", "w") as f:
        json.dump(choix, f, indent=2)


# ---------- 3. Le test ----------
def mesurer(feu, s, r):
    return {"rappel_1pct": (s[feu] > r["seuil_1pct"]).mean(),
            "fausses_alertes_1pct": (s[~feu] > r["seuil_1pct"]).mean(),
            "rappel_01pct": (s[feu] > r["seuil_01pct"]).mean(),
            "fausses_alertes_01pct": (s[~feu] > r["seuil_01pct"]).mean(),
            "AUPRC": average_precision_score(feu, s)}


def ecrire(chemin, lignes):
    with open(chemin, "w", newline="") as f:
        w = csv.DictWriter(f, lignes[0].keys())
        w.writeheader()
        w.writerows(lignes)


def tester():
    test = np.load("data/test.npz")
    images, taille, manuel, incendie = (test[c] for c in ("images", "taille_foyer", "manuel", "incendie"))
    with open("results/reglages.json") as f:
        reglages = json.load(f)

    globaux, par_taille, par_incendie, tous_scores = [], [], [], {}
    for nom, (modele, type_score) in METHODES.items():
        r = reglages[nom]
        s = calculer_scores(images, modele, type_score, [(r["alpha"], r["k"])])[(r["alpha"], r["k"])]
        tous_scores[nom] = s
        annote = manuel >= 0
        globaux.append({"methode": nom, "masques": "main", **mesurer(manuel[annote] == 1, s[annote], r)})
        globaux.append({"methode": nom, "masques": "auto", **mesurer(taille > 0, s, r)})
        for bas, haut in [(1, 4), (5, 9), (10, 40), (41, 10**9)]:   # taille du plus grand foyer du patch
            dedans = (taille >= bas) & (taille <= haut)
            par_taille.append({"methode": nom, "taille_min": bas, "nb_patches": int(dedans.sum()),
                               "rappel_1pct": (s[dedans] > r["seuil_1pct"]).mean()})
        for f in np.unique(incendie):
            ici = annote & (incendie == f)
            par_incendie.append({"methode": nom, "incendie": f, "nb_feu": int((manuel[ici] == 1).sum()),
                                 **mesurer(manuel[ici] == 1, s[ici], r)})
    ecrire("results/test_global.csv", globaux)
    ecrire("results/test_par_taille.csv", par_taille)
    ecrire("results/test_par_incendie.csv", par_incendie)
    np.savez("results/scores_test.npz", **tous_scores)
    for g in globaux:
        print({c: v if isinstance(v, str) else round(float(v), 3) for c, v in g.items()})


if __name__ == "__main__":
    {"reglage": regler, "test": tester}[sys.argv[1]]()
