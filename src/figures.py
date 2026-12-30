"""Cree toutes les figures du rapport.   python src/figures.py"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from detection import carte_spectrale, charger_vae
from donnees import DOSSIER
from entrainement import en_tenseur

BLEU, ORANGE, GRIS = "#2F6B8A", "#D2571E", "#8A8F94"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def lire_csv(nom):
    with open(f"results/{nom}.csv") as f:
        return list(csv.DictReader(f))


def montrer(ax, image, titre="", **options):
    ax.imshow(image, **options)
    ax.set_title(titre, fontsize=9)
    ax.axis("off")


def sauver(nom):
    plt.savefig(f"results/{nom}.png", dpi=150, bbox_inches="tight")
    plt.close()


def reconstruire(vae, patches):
    with torch.no_grad():
        return vae(en_tenseur(patches).cpu())[0]


def pour_affichage(t):
    return t.permute(0, 2, 3, 1).numpy()


def figure_donnees():
    noms = [l["file_name"] for l in csv.DictReader(open(f"{DOSSIER}/summary.csv"))
            if l["fire"] == "Sugar" and int(l["fire_px"]) > 1000][:3]
    _, axes = plt.subplots(2, 3, figsize=(8, 5.4))
    for k, nom in enumerate(noms):
        montrer(axes[0, k], Image.open(f"{DOSSIER}/images/{nom}"), "Image (B12, B11, B8A)")
        montrer(axes[1, k], np.array(Image.open(f"{DOSSIER}/masks/{nom}")) == 1, "Masque de feu", cmap="gray")
    sauver("fig_donnees")


def figure_courbes():
    _, (g, d) = plt.subplots(1, 2, figsize=(9, 3.2))
    for mode, nom, couleur in [("vae", "VAE (étape 1)", GRIS), ("vae_suite", "VAE seul (suite)", BLEU),
                               ("wgan", "VAE-WGAN", ORANGE)]:
        h = lire_csv(f"historique_{mode}")
        debut = 0 if mode == "vae" else len(lire_csv("historique_vae"))
        g.plot([debut + int(l["epoque"]) for l in h], [float(l["l1_validation"]) for l in h], color=couleur, label=nom)
    g.set(title="Erreur de reconstruction (validation sans feu)", xlabel="Époque", ylabel="Erreur L1")
    g.legend(frameon=False)
    h = lire_csv("historique_wgan")
    d.plot([int(l["epoque"]) for l in h], [float(l["ecart_critique"]) for l in h], color=ORANGE)
    d.set(title="Écart estimé par le critique", xlabel="Époque du VAE-WGAN", ylabel="note(vraies) - note(produites)")
    plt.tight_layout()
    sauver("fig_courbes")


def figure_reconstructions(val):
    normaux = val["images"][np.where(val["taille_foyer"] == 0)[0][::1900][:7]]
    lignes = [("Original", normaux / 255)] + [
        (nom, pour_affichage(reconstruire(charger_vae(m), normaux)))
        for nom, m in [("VAE seul", "vae_suite"), ("VAE-WGAN", "wgan")]]
    _, axes = plt.subplots(3, 7, figsize=(9, 4))
    for i, (nom, images) in enumerate(lignes):
        for j in range(7):
            montrer(axes[i, j], images[j], nom if j == 0 else "")
    sauver("fig_reconstructions")


def figure_generation():
    torch.manual_seed(0)
    with torch.no_grad():
        images = pour_affichage(charger_vae("wgan").decoder(torch.randn(16, 128)))
    _, axes = plt.subplots(2, 8, figsize=(9, 2.4))
    for ax, image in zip(axes.flat, images):
        montrer(ax, image)
    sauver("fig_generation")


def figure_anomalies(test, choisis, nom_figure):
    """Image, reconstruction, carte d'anomalie et masque annote a la main."""
    patches = test["images"][choisis]
    x, x_rec = en_tenseur(patches).cpu(), reconstruire(charger_vae("wgan"), patches)
    cartes = carte_spectrale(x, x_rec, alpha=1).numpy()
    _, axes = plt.subplots(len(choisis), 4, figsize=(7, 1.75 * len(choisis)))
    for ligne, n in enumerate(choisis):
        i, j = test["i"][n], test["j"][n]
        masque = np.array(Image.open(f"{DOSSIER}/analyst_review/hand_masks/{test['fichier'][n]}"))[i:i + 64, j:j + 64]
        titres = ["Image", "Reconstruction", "Carte d'anomalie", "Masque manuel"] if ligne == 0 else [""] * 4
        montrer(axes[ligne, 0], patches[ligne], titres[0])
        montrer(axes[ligne, 1], pour_affichage(x_rec)[ligne], titres[1])
        montrer(axes[ligne, 2], cartes[ligne], titres[2], cmap="inferno", vmin=0, vmax=0.4)
        montrer(axes[ligne, 3], masque, titres[3], cmap="gray", vmin=0, vmax=1)
    sauver(nom_figure)


def figure_tailles():
    lignes = lire_csv("test_par_taille")
    _, ax = plt.subplots(figsize=(7.5, 3.4))
    methodes = [("Regle sans IA", "Règle sans IA", GRIS), ("VAE-WGAN, score simple", "VAE-WGAN, score simple", BLEU),
                ("VAE-WGAN, score spectral", "VAE-WGAN, score spectral", ORANGE)]
    for k, (cle, nom, couleur) in enumerate(methodes):
        valeurs = [100 * float(l["rappel_1pct"]) for l in lignes if l["methode"] == cle]
        barres = ax.bar(np.arange(4) + (k - 1) * 0.27, valeurs, 0.25, color=couleur, label=nom)
        ax.bar_label(barres, fmt="%.0f", fontsize=8)
    nb = [l["nb_patches"] for l in lignes[:4]]
    ax.set_xticks(range(4), [f"{t}\n({n} patches)" for t, n in zip(["moins de 5 px", "5 à 9 px", "10 à 40 px", "plus de 40 px"], nb)])
    ax.set(ylabel="Patches détectés (%)", ylim=(0, 119), xlabel="Taille du plus grand foyer du patch")
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center")
    sauver("fig_tailles")


if __name__ == "__main__":
    val, test = np.load("data/val.npz"), dict(np.load("data/test.npz"))
    score = np.load("results/scores_test.npz")["VAE-WGAN, score spectral"]
    figure_donnees()
    figure_courbes()
    figure_reconstructions(val)
    figure_generation()
    feux, normaux = np.where(test["manuel"] == 1)[0], np.where(test["manuel"] == 0)[0]
    par_score = feux[np.argsort(-score[feux])]
    figure_anomalies(test, par_score[[len(par_score) // 10, len(par_score) // 4, len(par_score) // 2]], "fig_detections")
    figure_anomalies(test, par_score[-4:], "fig_feux_rates")
    figure_anomalies(test, normaux[np.argsort(-score[normaux])[:6]], "fig_fausses_alertes")
    figure_tailles()
    print("Figures enregistrees dans results/")
