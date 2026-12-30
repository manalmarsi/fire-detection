# Détection précoce des feux de forêt par VAE-WGAN-GP

Mini-projet du module Intelligence artificielle générative. Marsi Manal, Ouannani Manal, Foudi Ahmed.

Un modèle génératif apprend à redessiner des paysages **sans feu**. Sur une nouvelle image, ce qu'il redessine mal **et** qui ressemble à un feu en infrarouge déclenche une alerte.

## Installation

```bash
pip install -r requirements.txt
```

Télécharger ensuite les images en suivant [data/README.md](data/README.md).

## Lancer le projet, dans l'ordre

Toutes les commandes se lancent depuis la racine du projet.

```bash
python src/verifications.py            # petits contrôles
python src/donnees.py                  # découpe les images en patches
python src/entrainement.py vae         # étape 1 : le VAE
python src/entrainement.py vae_suite   # témoin : le VAE continue sans critique
python src/entrainement.py wgan        # étape 2 : le VAE-WGAN-GP
python src/detection.py reglage        # seuils, sur la validation
python src/detection.py test           # test final
python src/incertitude.py              # les écarts sont-ils dus au hasard ?
python src/figures.py                  # figures
```

## Organisation

| Dossier | Contenu |
|---|---|
| `src/` | Le code |
| `docs/DOCUMENTATION.md` | Le code expliqué pas à pas |
| `docs/RESULTATS.md` | Les résultats expliqués |
| `docs/QUESTIONS_PROF.md` | Questions et réponses pour l'oral |
| `notebooks/` | Démonstration avec les modèles entraînés |
| `models/` | Modèles entraînés |
| `results/` | Tableaux et figures |
| `rapport/`, `presentation/` | Rapport LaTeX et slides |

## Résultats

Test sur 233 images annotées à la main, 4 incendies jamais vus, seuil réglé sur la validation à 1 % de fausses alertes.

| Méthode | Rappel | Fausses alertes | AUPRC |
|---|---|---|---|
| Règle sans IA | 78,8 % | 1,3 % | 0,777 |
| VAE-WGAN, score simple | 8,5 % | 1,4 % | 0,145 |
| VAE seul, score spectral | 85,2 % | 1,4 % | 0,855 |
| VAE-WGAN, score spectral | 84,7 % | 1,4 % | 0,850 |

Le score spectral est décisif. Le critique du WGAN n'apporte pas de gain mesurable par rapport au VAE seul.

## Données

California Sentinel-2 Active-Fire Segmentation Dataset v1.0.0, Mitra, Narimani et Farajpoor (2026), [doi:10.5281/zenodo.22713948](https://doi.org/10.5281/zenodo.22713948), CC BY 4.0. Images découpées en patches. Contient des données Copernicus Sentinel modifiées [2020-2026].
