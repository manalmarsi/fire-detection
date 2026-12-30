"""Les deux reseaux du projet : le VAE (le dessinateur) et le Critique (le WGAN)."""
import torch
import torch.nn as nn

TAILLE_LATENTE = 128


class VAE(nn.Module):
    """Resume une image (3, 64, 64) en un code z de 128 nombres, puis la redessine."""

    def __init__(self):
        super().__init__()
        # Encodeur : chaque couche divise la taille de l'image par 2
        self.encodeur = nn.Sequential(
            nn.Conv2d(3, 16, 4, stride=2, padding=1), nn.BatchNorm2d(16), nn.LeakyReLU(0.2),     # 64 -> 32
            nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2),    # 32 -> 16
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),  # 16 -> 8
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2), # 8 -> 4
            nn.Flatten(),                                                                        # 128*4*4 = 2048
        )
        self.couche_mu = nn.Linear(2048, TAILLE_LATENTE)
        self.couche_logvar = nn.Linear(2048, TAILLE_LATENTE)

        # Decodeur : le chemin inverse. C'est AUSSI le generateur du WGAN.
        self.couche_entree = nn.Linear(TAILLE_LATENTE, 2048)
        self.decodeur = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),  # 4 -> 8
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),    # 8 -> 16
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(),     # 16 -> 32
            nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1), nn.Sigmoid(),                       # 32 -> 64
        )

    def decoder(self, z):
        h = self.couche_entree(z).view(-1, 128, 4, 4)
        return self.decodeur(h)

    def forward(self, x):
        h = self.encodeur(x)
        mu, logvar = self.couche_mu(h), self.couche_logvar(h)
        if self.training:
            epsilon = torch.randn_like(mu)               # le hasard est isole ici
            z = mu + torch.exp(0.5 * logvar) * epsilon   # reparametrisation
        else:
            z = mu                                       # en test : pas de hasard
        return self.decoder(z), mu, logvar


class Critique(nn.Module):
    """Donne une note de realisme a une image. Ni BatchNorm, ni sigmoide."""

    def __init__(self):
        super().__init__()
        self.reseau = nn.Sequential(
            nn.Conv2d(3, 16, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(2048, 1),
        )

    def forward(self, x):
        return self.reseau(x)


if __name__ == "__main__":   # petit test : python src/modele.py
    x = torch.rand(4, 3, 64, 64)
    print("VAE      :", VAE()(x)[0].shape)      # attendu (4, 3, 64, 64)
    print("Critique :", Critique()(x).shape)    # attendu (4, 1)
