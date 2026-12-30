"""Petits controles calcules a la main.   python src/verifications.py"""
import numpy as np
import torch

from detection import carte_spectrale, mesurer, moyenne_top_k, seuil
from donnees import taille_des_foyers
from entrainement import mode_entrainement, penalite_gradient
from modele import VAE, Critique


def pixel(b12, b8a):
    """Une image d'un seul pixel dont l'ecart vaut exactement (b12, b8a) apres mise a l'echelle."""
    return torch.tensor([b12 / 0.60, 0.0, b8a / 0.45]).view(1, 3, 1, 1)


# 1. Le score spectral sur les quatre cas du plan (alpha = 1)
for cas, b12, b8a, attendu in [("feu", 0.40, 0.02, 0.38), ("nuage", 0.20, 0.25, 0.0),
                               ("zone sombre", -0.10, -0.50, 0.0), ("zone brulee", 0.05, -0.20, 0.05)]:
    obtenu = carte_spectrale(pixel(b12, b8a), torch.zeros(1, 3, 1, 1), alpha=1).item()
    assert abs(obtenu - attendu) < 1e-6, cas

# 2. Moyenne des 2 plus grands parmi 1, 2, 3, 4 = 3,5
assert moyenne_top_k(torch.tensor([[[1.0, 2.0], [3.0, 4.0]]]), 2).item() == 3.5

# 3. Deux foyers : un de 3 pixels, un de 1 pixel
masque = np.zeros((6, 6), int)
masque[0, 0] = masque[0, 1] = masque[1, 2] = masque[5, 5] = 1    # (1,2) touche (0,1) en diagonale
tailles = taille_des_foyers(masque)
assert tailles[0, 0] == 3 and tailles[5, 5] == 1 and tailles[3, 3] == 0

# 4. Rappel 1/2 et fausses alertes 1/4
m = mesurer(np.array([1, 1, 0, 0, 0, 0]) == 1, np.array([.9, .1, .8, .2, .2, .2]),
            {"seuil_1pct": 0.5, "seuil_01pct": 0.5})
assert m["rappel_1pct"] == 0.5 and m["fausses_alertes_1pct"] == 0.25
assert abs((np.arange(1000) > seuil(np.arange(1000), 0.01)).mean() - 0.01) < 1e-9

# 5. Tailles des reseaux, et reconstruction identique d'une fois a l'autre en mode test
x = torch.rand(4, 3, 64, 64)
vae, critique = VAE().eval(), Critique()
assert vae(x)[0].shape == x.shape and critique(x).shape == (4, 1)
assert torch.equal(vae(x)[0], vae(x)[0])

# 6. Penalite : un critique lineaire de gradient 2 donne (2 - 1)^2 = 1
poids = torch.zeros(1, 3, 64, 64)
poids[0, 0, 0, 0] = 2.0
assert abs(penalite_gradient(lambda im: (im * poids).flatten(1).sum(1), x, x).item() - 1) < 1e-5

# 7. BatchNorm fige : ses moyennes ne changent plus, mais le tirage au hasard de z reste actif
mode_entrainement(vae, figer_batchnorm=True)
avant = vae.decodeur[1].running_mean.clone()
r1, r2 = vae(x)[0], vae(x)[0]
assert torch.equal(avant, vae.decodeur[1].running_mean) and not torch.equal(r1, r2)
print("Toutes les verifications sont bonnes.")
