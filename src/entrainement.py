"""Entrainement en deux etapes.
    python src/entrainement.py vae        -> etape 1 : le VAE seul
    python src/entrainement.py wgan       -> etape 2 : VAE + critique (VAE-WGAN-GP)
    python src/entrainement.py vae_suite  -> temoin  : le VAE continue SANS critique
Les etapes wgan et vae_suite partent du meme VAE et durent aussi longtemps :
la seule difference entre elles est le critique, donc la comparaison est juste.
"""
import csv
import sys

import numpy as np
import torch
import torch.nn.functional as F

from modele import VAE, Critique, TAILLE_LATENTE

GRAINE = 42
TAILLE_LOT = 64
EPOQUES_VAE = 20
EPOQUES_SUITE = 10
BETA = 0.1         # poids de la KL
GAMMA = 0.001      # poids du critique dans la perte du VAE
LAMBDA = 10        # poids de la penalite de gradient
N_CRITIQUE = 3     # mises a jour du critique pour une mise a jour du VAE
APPAREIL = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(4)   # plus rapide que 8 sur un processeur a 4 coeurs


def en_tenseur(patches):
    """Entiers 0-255 (N, 64, 64, 3) -> nombres entre 0 et 1 (N, 3, 64, 64)."""
    return torch.from_numpy(patches).permute(0, 3, 1, 2).float().to(APPAREIL) / 255


def perte_vae(x_rec, x, mu, logvar):
    reconstruction = F.l1_loss(x_rec, x)
    kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(dim=1).mean()
    kl = kl / x[0].numel()    # ramenee a un pixel, comme la reconstruction
    return reconstruction + BETA * kl


def penalite_gradient(critique, vraies, fausses):
    """La norme du gradient du critique doit rester proche de 1."""
    t = torch.rand(len(vraies), 1, 1, 1, device=vraies.device)
    melange = (t * vraies + (1 - t) * fausses).requires_grad_(True)
    gradient = torch.autograd.grad(critique(melange).sum(), melange, create_graph=True)[0]
    norme = gradient.flatten(1).norm(dim=1)
    return ((norme - 1) ** 2).mean()


def images_produites(vae, x):
    """Moitie reconstructions, moitie images inventees a partir de bruit."""
    x_rec, mu, logvar = vae(x)
    moitie = len(x) // 2
    inventees = vae.decoder(torch.randn(moitie, TAILLE_LATENTE, device=x.device))
    return torch.cat([x_rec[:moitie], inventees]), x_rec, mu, logvar


def etape_critique(vae, critique, opt_critique, x):
    with torch.no_grad():     # ici on n'entraine que le critique
        fausses = images_produites(vae, x)[0]
    ecart = critique(x).mean() - critique(fausses).mean()   # distance de Wasserstein estimee
    perte = -ecart + LAMBDA * penalite_gradient(critique, x, fausses)
    opt_critique.zero_grad()
    perte.backward()
    opt_critique.step()
    return ecart.item()


def etape_vae(vae, opt_vae, x, critique=None):
    if critique is None:
        x_rec, mu, logvar = vae(x)
        perte = perte_vae(x_rec, x, mu, logvar)
    else:
        fausses, x_rec, mu, logvar = images_produites(vae, x)
        perte = perte_vae(x_rec, x, mu, logvar) - GAMMA * critique(fausses).mean()
    opt_vae.zero_grad()
    perte.backward()
    opt_vae.step()
    return perte.item()


def mode_entrainement(vae, figer_batchnorm):
    """En 2e phase on fige BatchNorm : sinon ses moyennes melangent les
    reconstructions et les images inventees, et le modele se degrade en test."""
    vae.train()
    if figer_batchnorm:
        for couche in vae.modules():
            if isinstance(couche, torch.nn.BatchNorm2d):
                couche.eval()


@torch.no_grad()
def erreur_validation(vae, patches):
    vae.eval()
    erreurs = [F.l1_loss(vae(x)[0], x).item() for x in map(en_tenseur, np.array_split(patches, 20))]
    return float(np.mean(erreurs))


def entrainer(mode):
    torch.manual_seed(GRAINE)
    np.random.seed(GRAINE)
    train = np.load("data/train.npy")
    val = np.load("data/val.npz")
    val_normal = val["images"][val["taille_foyer"] == 0][:4000]   # validation SANS feu

    vae = VAE().to(APPAREIL)
    critique, opt_critique = None, None
    if mode != "vae":
        vae.load_state_dict(torch.load("models/vae.pt", map_location=APPAREIL))
    if mode == "wgan":
        critique = Critique().to(APPAREIL)
        opt_critique = torch.optim.Adam(critique.parameters(), lr=1e-4, betas=(0.0, 0.9))
    opt_vae = torch.optim.Adam(vae.parameters(), lr=1e-3 if mode == "vae" else 1e-4)

    historique = []
    for epoque in range(1, (EPOQUES_VAE if mode == "vae" else EPOQUES_SUITE) + 1):
        mode_entrainement(vae, figer_batchnorm=(mode != "vae"))
        ordre = np.random.permutation(len(train))
        pertes, ecarts = [], []
        for n, debut in enumerate(range(0, len(train) - TAILLE_LOT + 1, TAILLE_LOT), start=1):
            x = en_tenseur(train[ordre[debut:debut + TAILLE_LOT]])
            if mode == "wgan":
                ecarts.append(etape_critique(vae, critique, opt_critique, x))
                if n % N_CRITIQUE != 0:    # le VAE n'avance qu'un lot sur 3
                    continue
            elif mode == "vae_suite" and n % N_CRITIQUE != 0:
                continue                   # meme nombre de mises a jour que wgan
            pertes.append(etape_vae(vae, opt_vae, x, critique))
        ligne = {"epoque": epoque, "perte_train": np.mean(pertes),
                 "l1_validation": erreur_validation(vae, val_normal),
                 "ecart_critique": np.mean(ecarts) if ecarts else 0}
        historique.append(ligne)
        print(mode, {k: round(float(v), 5) for k, v in ligne.items()}, flush=True)

    torch.save(vae.state_dict(), f"models/{mode}.pt")
    with open(f"results/historique_{mode}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, historique[0].keys())
        w.writeheader()
        w.writerows(historique)


if __name__ == "__main__":
    entrainer(sys.argv[1])
