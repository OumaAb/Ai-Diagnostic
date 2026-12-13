# AI Diagnostic : détection de pneumonie sur radiographie thoracique
 
Application web d'aide à la décision qui estime la probabilité de pneumonie à partir d'une radiographie thoracique de face, et explique sa réponse avec une carte de chaleur Grad-CAM. Le dépôt couvre toute la chaîne : préparation des données, entraînement et comparaison de modèles, évaluation, application Gradio, conteneurisation Docker et déploiement automatisé sur AWS.
 
> **Avertissement.** Ce projet est un prototype pédagogique. Ce n'est pas un dispositif médical et il ne remplace pas l'avis d'un professionnel de santé. Il repose uniquement sur des données publiques et n'utilise aucune donnée de patient réel.
 
---
 
## Sommaire
 
1. [Aperçu](#1-aperçu)
2. [Résultats](#2-résultats)
3. [Architecture du projet](#3-architecture-du-projet)
4. [Structure du dépôt](#4-structure-du-dépôt)
5. [Données](#5-données)
6. [Modèle et entraînement](#6-modèle-et-entraînement)
7. [Évaluation et explicabilité](#7-évaluation-et-explicabilité)
8. [Application web](#8-application-web)
9. [Utilisation du module de prédiction](#9-utilisation-du-module-de-prédiction)
10. [Installation et lancement](#10-installation-et-lancement)
11. [Tests](#11-tests)
12. [Docker](#12-docker)
13. [CI/CD et déploiement AWS](#13-cicd-et-déploiement-aws)
14. [Reproductibilité](#14-reproductibilité)
15. [Limites](#15-limites)
16. [Perspectives](#16-perspectives)
17. [Références](#17-références)
 
---
 
## 1. Aperçu
 
| Élément | Détail |
|---|---|
| Tâche | Classification binaire : `NORMAL` (0) / `PNEUMONIA` (1) |
| Jeu de données | Chest X-Ray Images (Pneumonia), Kermany et al., 2018 |
| Modèle retenu | DenseNet121 (transfer learning, ImageNet) |
| Explicabilité | Grad-CAM |
| Interface | Gradio |
| Conteneurisation | Docker |
| Intégration et déploiement continus | GitHub Actions, Amazon ECR, Amazon EC2, AWS Systems Manager, OIDC |
 
Ce que fait l'application : l'utilisateur charge une radiographie (JPEG ou PNG) et obtient, en quelques secondes, un verdict, la probabilité estimée de pneumonie, une carte de chaleur Grad-CAM superposée à l'image, et un rappel permanent que l'outil ne remplace pas un médecin.
 
---
 
## 2. Résultats
 
### 2.1 Comparaison des architectures (jeu de validation)
 
Les deux modèles ont été entraînés dans les mêmes conditions (mêmes données, mêmes réglages, même graine).
 
| Essai | Architecture | Epochs | AUC | Sensibilité | Spécificité | Durée | Poids |
|---|---|---|---|---|---|---|---|
| E1 | ResNet50 | 10 | 0,9971 | 0,9722 | 0,9759 | 9,4 min | ≈ 94 Mo |
| E2 | DenseNet121 | 8 | 0,9970 | **0,9874** | 0,9759 | 5,9 min | **≈ 28 Mo** |
 
**DenseNet121 est retenu.** Les deux AUC sont pratiquement identiques ; le choix repose sur la sensibilité (rater une pneumonie est l'erreur la plus grave), puis sur la taille et la rapidité. Il est fait sur la validation uniquement.
 
### 2.2 Performances finales (jeu de test, 880 images, seuil 0,55)
 
| Métrique | Valeur |
|---|---|
| Accuracy | 95,91 % |
| Précision (PNEUMONIA) | 98,25 % |
| Sensibilité | 96,10 % |
| Spécificité | 95,40 % |
| F1-score | 97,16 % |
| ROC-AUC | 99,20 % |
| Faux positifs / faux négatifs | 11 / 25 |
 
Le jeu de test n'a été utilisé qu'une seule fois, après le choix du modèle et du seuil sur la validation. Les performances y sont légèrement inférieures à celles de la validation, ce qui est attendu pour un ensemble indépendant.
 
Cibles du cahier des charges : sensibilité ≥ 90 % et AUC ≥ 0,90. Elles sont atteintes.
 
---
 
## 3. Architecture du projet
 
```
Données (Kaggle)
      │  découpage par patient → train.csv / val.csv / test.csv
      ▼
Entraînement (Kaggle Notebooks, GPU)  ──►  best_model.pt + config.json
      │                                         │
      ▼                                         ▼
 Évaluation sur le test                  model_utils.py, gradcam_utils.py
 (métriques, ROC, Grad-CAM)                      │
                                                 ▼
                                          app.py (Gradio)
                                                 │
                                                 ▼
GitHub ──► GitHub Actions ──► tests ──► Docker ──► Amazon ECR ──► EC2 (via SSM)
```
 
L'architecture applicative repose sur trois modules :
 
| Module | Rôle |
|---|---|
| `app.py` | Point d'entrée Gradio : interface, vérification de l'image, appel de la prédiction, affichage du résultat et de la carte Grad-CAM |
| `model_utils.py` | Construction de l'architecture, chargement des poids, prétraitement, probabilités par softmax |
| `gradcam_utils.py` | Génération des cartes de chaleur Grad-CAM sur la couche cible du réseau |
 
---
 
## 4. Structure du dépôt
 
```
Ai-Diagnostic/
├── .github/
│   └── workflows/
│       └── ci.yml                  # pipeline CI/CD (tests, build, déploiement)
├── notebooks/
│   └── 02-entrainement-modeles.ipynb   # entraînement et comparaison ResNet50 / DenseNet121
├── tests/
│   └── test_model_utils.py         # tests automatiques de model_utils
├── app.py                          # application Gradio
├── model_utils.py                  # chargement du modèle et prédiction
├── gradcam_utils.py                # cartes de chaleur Grad-CAM
├── config.json                     # paramètres du modèle (architecture, classes, prétraitement)
├── best_model.pt                   # poids du modèle retenu (≈ 27 Mo)
├── conftest.py                     # permet à pytest de trouver les modules à la racine
├── Dockerfile                      # image de l'application
├── .dockerignore
├── .gitignore
├── requirements.txt                # dépendances Python
├── README.md
├── results.csv                     # tableau comparatif des essais d'entraînement
├── E1_resnet50_lr1e-4_curves.png   # courbes d'entraînement ResNet50
├── E2_densenet121_lr1e-4_curves.png# courbes d'entraînement DenseNet121
├── RAPPORT DE PROJET version final.pdf
└── presentation-AI.pdf
```
 
---
 
## 5. Données
 
### 5.1 Jeu de données
 
Chest X-Ray Images (Pneumonia) (Kermany et al., 2018) : radiographies thoraciques pédiatriques, deux classes (`NORMAL`, `PNEUMONIA`), organisées d'origine en trois dossiers (`train`, `val`, `test`). Après exclusion des fichiers système, le jeu contient 5 860 images valides (27,08 % NORMAL, 72,92 % PNEUMONIA).
 
### 5.2 Problèmes identifiés et traitements
 
| Difficulté | Traitement |
|---|---|
| Dossier de validation d'origine trop petit (18 images) | Nouvelle organisation des données |
| Plusieurs images par patient | Identifiant patient extrait des noms de fichiers (expressions régulières) et découpage **par patient** |
| Chevauchement de patients avec un découpage au niveau des images (411 patients communs entre train et validation, 433 entre train et test) | Découpage au niveau des patients, avec vérification automatique |
| Déséquilibre des classes | Perte pondérée, évaluation par sensibilité, spécificité et AUC |
| Un seul centre, population pédiatrique | Limite signalée (voir section 15) |
 
### 5.3 Répartition finale
 
| Ensemble | Images | Patients | NORMAL | PNEUMONIA |
|---|---|---|---|---|
| Entraînement | 2 993 | 1 739 | 1 039 | 1 954 |
| Validation | 562 | 307 | 166 | 396 |
| Test | 880 | 744 | 239 | 641 |
 
Les images dont le patient apparaît dans le test ont été retirées de l'entraînement et de la validation. La vérification automatique confirme qu'**aucun patient n'est commun entre les trois ensembles**.
 
### 5.4 Manifestes
 
Les trois fichiers `train.csv`, `val.csv` et `test.csv` décrivent chaque ensemble avec les colonnes :
 
| Colonne | Contenu |
|---|---|
| `image_path` | Chemin relatif de l'image |
| `label` | `0` (NORMAL) ou `1` (PNEUMONIA) |
| `patient_id` | Identifiant du patient |
 
Les radiographies ne sont pas versionnées dans ce dépôt.
 
---
 
## 6. Modèle et entraînement
 
### 6.1 Transfer learning
 
L'entraînement utilise des réseaux pré-entraînés sur ImageNet (ResNet50 et DenseNet121, fournis par `torchvision`). Leur dernière couche, qui donne 1 000 sorties, est remplacée par une couche linéaire à **2 sorties** (NORMAL, PNEUMONIA). Le réseau est ensuite ajusté sur les radiographies. Cette approche convient à un jeu d'environ 3 000 images d'entraînement, trop petit pour entraîner un réseau profond à partir de zéro.
 
### 6.2 Prétraitement
 
| Étape | Valeur |
|---|---|
| Conversion | RGB (3 canaux) |
| Taille | 224 × 224 |
| Normalisation | mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` (ImageNet) |
| Augmentation (entraînement uniquement) | rotation ±10°, variation de luminosité et de contraste de 20 % |
 
Le retournement horizontal est volontairement exclu : l'anatomie thoracique est asymétrique (position du cœur). La validation n'est pas augmentée, afin que les comparaisons entre essais restent équitables.
 
### 6.3 Déséquilibre des classes
 
L'ensemble d'entraînement contient environ 65 % d'images PNEUMONIA. La fonction de perte `CrossEntropyLoss` est pondérée avec des poids de classes inversement proportionnels aux effectifs :
 
| Classe | Poids |
|---|---|
| NORMAL | 1,4403 |
| PNEUMONIA | 0,7659 |
 
### 6.4 Procédure d'entraînement
 
| Paramètre | Valeur |
|---|---|
| Optimiseur | Adam |
| Taux d'apprentissage | 10⁻⁴ |
| Taille de lot | 32 |
| Epochs maximum | 10 |
| Arrêt anticipé | patience de 3 sur l'AUC de validation |
| Sélection | le point de contrôle de meilleure AUC de validation est conservé |
| Graine aléatoire | 42 |
| Environnement | Kaggle Notebooks, GPU Tesla T4, PyTorch 2.11 |
 
À chaque epoch, le modèle parcourt les images d'entraînement par lots : il prédit, la fonction de perte mesure l'erreur, puis les poids sont corrigés (rétropropagation et optimiseur Adam). Il est ensuite évalué sur la validation, qui n'intervient jamais dans la correction des poids. Chaque essai est consigné dans `results.csv`.
 
Aucun entraînement n'a été réalisé sur un ordinateur personnel : le calcul s'exécute sur des serveurs distants gratuits.
 
### 6.5 Fichiers du modèle
 
| Fichier | Rôle |
|---|---|
| `best_model.pt` | Poids du DenseNet121 retenu (≈ 27 Mo) |
| `config.json` | Architecture, classes, taille d'image, normalisation, couche Grad-CAM, graine |
| `model_utils.py` | Reconstruction du réseau, chargement des poids, prédiction |
 
Contenu de `config.json` :
 
```json
{
  "architecture": "densenet121",
  "weights_file": "best_model.pt",
  "classes": ["NORMAL", "PNEUMONIA"],
  "image_size": 224,
  "mean": [0.485, 0.456, 0.406],
  "std": [0.229, 0.224, 0.225],
  "channels": 3,
  "gradcam_target_layer": "features[-1]",
  "seed": 42
}
```
 
La vérification de la livraison consiste à recharger le modèle uniquement à partir de ces trois fichiers, sur CPU, et à l'évaluer sur la validation : les métriques retrouvées sont identiques à celles de l'entraînement (AUC 0,997 ; sensibilité 0,9874 ; spécificité 0,9759).
 
---
 
## 7. Évaluation et explicabilité
 
### 7.1 Choix du seuil de décision
 
Le seuil est choisi sur la **validation** (jamais sur le test), en testant des valeurs de 0,05 à 0,95 et en retenant celle qui maximise l'indice de Youden (`J = sensibilité + spécificité − 1`). La valeur obtenue est **0,55** :
 
- `P(PNEUMONIA) ≥ 0,55` : prédiction PNEUMONIA ;
- `P(PNEUMONIA) < 0,55` : prédiction NORMAL.
 
### 7.2 Évaluation sur le test
 
L'évaluation finale porte sur 880 images, avec le seuil de 0,55 conservé sans modification. Elle comprend les métriques de classification, la courbe ROC, la matrice de confusion (voir section 2.2) et l'analyse des erreurs : 11 faux positifs et 25 faux négatifs. Les faux négatifs, qui correspondent à des pneumonies non détectées, font l'objet d'une attention particulière.
 
### 7.3 Grad-CAM
 
Grad-CAM produit une carte de chaleur des régions ayant contribué au score de la classe prédite. La carte est calculée sur la couche cible `features[-1]` de DenseNet121 (indiquée dans `config.json`), redimensionnée à la taille de l'image et superposée à la radiographie. Des exemples de vrais négatifs, vrais positifs, faux positifs et faux négatifs ont été examinés.
 
Cette visualisation est indicative : les zones colorées représentent des régions contributives pour le modèle, pas une preuve de lésion, et ne remplacent pas une interprétation médicale.
 
---
 
## 8. Application web
 
L'application est développée avec **Gradio** (API Blocks). Elle ne comporte pas de backend séparé : le même programme sert l'interface et appelle le code d'inférence.
 
### 8.1 Fonctionnalités
 
| Fonctionnalité | Description |
|---|---|
| Chargement d'image | Radiographie au format JPEG ou PNG |
| Verdict et probabilité | Classe prédite et probabilité estimée de pneumonie |
| Carte Grad-CAM | Superposée à la radiographie, calculée pour la classe PNEUMONIA |
| Seuil modifiable | Curseur démarrant à 0,55 pour observer le compromis entre pneumonies manquées et fausses alertes |
| Jauge | Position de la probabilité par rapport au seuil ; un message signale les résultats à moins de 0,15 du seuil |
| Contrôle des entrées | Message d'erreur clair si aucune image n'est fournie ou si le fichier n'est pas reconnu ; une image trop colorée pour être une radiographie est refusée (heuristique simple, pas un détecteur fiable) |
| Avertissement permanent | Bandeau toujours visible rappelant que l'outil ne remplace pas un médecin |
| Informations sur le modèle | Zone dépliable décrivant le modèle, ses performances et ses limites |
 
### 8.2 Composants Gradio
 
`Image` (entrée et sortie), `Slider` (seuil), `Button` (Analyser, Effacer), `HTML` (encadré de résultat) et `Accordion` (informations sur le modèle). Les erreurs destinées à l'utilisateur sont levées avec `gr.Error`.
 
### 8.3 Accès
 
L'application écoute sur le port **7860**. Une instance déployée sur AWS est accessible à l'adresse `http://16.16.208.187:7860/`. L'adresse IP publique de l'instance peut changer après un redémarrage de celle-ci.
 
---
 
## 9. Utilisation du module de prédiction
 
Le module `model_utils.py` expose quatre fonctions :
 
| Fonction | Rôle |
|---|---|
| `_build(arch)` | Reconstruit l'architecture (`resnet50` ou `densenet121`) avec une couche finale à 2 sorties |
| `load_model(weights_path, config_path, device)` | Lit `config.json`, reconstruit le réseau, charge les poids, renvoie `(model, cfg)` en mode évaluation |
| `predict(images, model, cfg, device)` | Prend une **liste d'images PIL** et renvoie un tableau `(N, 2)` : `[P(NORMAL), P(PNEUMONIA)]` |
| `get_target_layer(model, cfg)` | Renvoie la couche cible de Grad-CAM (`features[-1]` pour DenseNet121) |
 
```python
from PIL import Image
from model_utils import load_model, predict, get_target_layer
 
model, cfg = load_model("best_model.pt", "config.json")   # CPU par défaut
img = Image.open("radio.jpg")
 
probs = predict([img], model, cfg)
# probs[0][0] = P(NORMAL), probs[0][1] = P(PNEUMONIA)
 
target_layer = get_target_layer(model, cfg)               # pour Grad-CAM
```
 
Points à respecter :
 
- `predict` applique elle-même le redimensionnement et la normalisation : ne pas les refaire.
- Les deux colonnes de sortie somment à 1.
- Ordre des classes : `NORMAL = 0`, `PNEUMONIA = 1`, identique dans les données, la configuration et la sortie du modèle.
- Le seuil de décision se règle sur la colonne `PNEUMONIA` (0,55 par défaut dans l'application).
 
---
 
## 10. Installation et lancement
 
### 10.1 Prérequis
 
- Python 3.11
- Les fichiers `best_model.pt` et `config.json` à la racine du projet
 
### 10.2 Installation locale
 
```bash
git clone https://github.com/<compte>/Ai-Diagnostic.git
cd Ai-Diagnostic
 
python -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate
 
pip install -r requirements.txt
```
 
Sur une machine sans GPU, PyTorch peut être installé en version CPU, comme dans la CI :
 
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```
 
### 10.3 Lancement de l'application
 
```bash
python app.py
```
 
Ouvrir ensuite `http://localhost:7860` dans un navigateur et charger une radiographie.
 
---
 
## 11. Tests
 
```bash
pytest -v
```
 
Le test `tests/test_model_utils.py` construit un modèle initialisé aléatoirement (il n'a donc pas besoin de `best_model.pt`) et vérifie que `predict` :
 
- renvoie un tableau de forme `(N, 2)` ;
- produit des probabilités comprises entre 0 et 1 ;
- produit des lignes dont la somme vaut 1.
 
Le fichier `conftest.py` à la racine permet à pytest de trouver `model_utils.py` depuis le dossier `tests/`. Ces tests s'exécutent automatiquement dans GitHub Actions à chaque envoi de code et à chaque Pull Request.
 
---
 
## 12. Docker
 
Le `Dockerfile`, à la racine, définit l'environnement Python 3.11, installe les dépendances, copie les fichiers de l'application et du modèle, et lance l'application. L'image s'exécute avec un utilisateur non privilégié (`appuser`) et expose le port 7860.
 
Construction de l'image :
 
```bash
docker build -t ai-diagnostic .
```
 
Exécution :
 
```bash
docker run -d --name ai-diagnostic --restart unless-stopped -p 7860:7860 ai-diagnostic
```
 
| Option | Rôle |
|---|---|
| `-d` | Exécute le conteneur en arrière-plan |
| `--name ai-diagnostic` | Nom du conteneur |
| `--restart unless-stopped` | Redémarrage automatique, sauf arrêt manuel |
| `-p 7860:7860` | Publie le port de l'application |
 
Vérifications :
 
```bash
docker ps                      # le conteneur est actif
docker logs ai-diagnostic      # journaux de l'application
```
 
---
 
## 13. CI/CD et déploiement AWS
 
Le pipeline est défini dans `.github/workflows/ci.yml` (workflow `CI-CD`). Il se déclenche sur un `push` ou une `pull_request` vers la branche `main` et comporte deux jobs.
 
### 13.1 Job `tests` (intégration continue)
 
1. Récupération du code (`actions/checkout`).
2. Installation de Python 3.11.
3. Installation des dépendances : PyTorch et torchvision en version CPU, pytest, puis `requirements.txt`.
4. Exécution de `pytest -v`.
 
### 13.2 Job `deploy` (déploiement continu)
 
Ce job dépend de la réussite de `tests` et ne s'exécute que pour un `push` sur `main` (jamais pour une Pull Request).
 
1. **Authentification AWS par OIDC** : le workflow obtient des identifiants temporaires en assumant un rôle IAM (permission `id-token: write`), sans clé d'accès permanente stockée dans le dépôt.
2. **Connexion à Amazon ECR.**
3. **Construction et publication** de l'image Docker, taguée avec le SHA du commit (`${{ github.sha }}`), ce qui relie chaque image à une version précise du code.
4. **Déploiement sur EC2 via AWS Systems Manager** (`aws ssm send-command`, document `AWS-RunShellScript`) : l'instance s'authentifie auprès d'ECR, télécharge la nouvelle image, arrête et supprime l'ancien conteneur, puis lance le nouveau sur le port 7860 avec redémarrage automatique. Le workflow attend la fin de l'exécution et affiche le résultat.
 
### 13.3 Schéma
 
```
push sur main
     │
     ▼
Job tests (pytest)
     │  succès
     ▼
Job deploy
  OIDC → ECR login → docker build & push (tag = SHA du commit)
     │
     ▼
Systems Manager (Run Command) → EC2 : pull, stop, rm, run
```
 
### 13.4 Variables du dépôt GitHub
 
| Variable | Rôle |
|---|---|
| `AWS_REGION` | Région AWS (`eu-north-1`) |
| `ECR_REPOSITORY` | Nom du dépôt ECR (`ai-diagnostic`) |
| `EC2_INSTANCE_ID` | Identifiant de l'instance EC2 |
| `AWS_ROLE_ARN` | Rôle IAM assumé par GitHub Actions via OIDC |
 
### 13.5 Infrastructure AWS
 
| Service | Rôle |
|---|---|
| Amazon ECR | Registre privé des images Docker (`ai-diagnostic`) |
| Amazon EC2 | Instance Ubuntu avec Docker qui exécute le conteneur |
| AWS Systems Manager | Exécution des commandes de déploiement à distance, sans SSH interactif |
| IAM et OIDC | Deux rôles distincts : un pour GitHub Actions (publication ECR, envoi de commandes SSM), un pour l'instance EC2 (SSM, lecture ECR) |
 
Le port 7860 doit être autorisé dans le groupe de sécurité de l'instance. Aucun secret (clé, mot de passe) n'est stocké dans le dépôt.
 
---
 
## 14. Reproductibilité
 
- Graine aléatoire fixée à **42**.
- Versions : PyTorch 2.11.0 (GPU Tesla T4, Kaggle Notebooks) pour l'entraînement ; Python 3.11 pour l'application et la CI.
- Hyperparamètres et résultats de chaque essai enregistrés dans `results.csv`.
- Paramètres du modèle centralisés dans `config.json`, qui sert de source unique pour le prétraitement, l'évaluation et l'application.
- Image Docker standardisée, construite par la CI.
 
Les résultats d'un même entraînement peuvent différer légèrement d'une exécution à l'autre sur GPU, malgré la graine fixée.
 
---
 
## 15. Limites
 
- **Un seul centre, population pédiatrique** : aucune validation externe n'a été réalisée. Les résultats ne sont pas généralisables sans validation supplémentaire.
- **Source des données unique** : les performances ne garantissent pas un comportement identique avec d'autres équipements d'imagerie ou d'autres populations.
- **Composition du jeu de test** : l'ensemble de test (880 images) ne correspond pas nécessairement au test officiel du jeu Kaggle d'origine.
- **Identifiants patients** extraits des noms de fichiers : l'unification de certains formats peut retirer des images supplémentaires.
- **Déséquilibre des classes** persistant après la préparation (PNEUMONIA reste majoritaire).
- **Validation plus favorable que le test** : la validation provient des mêmes sources que l'entraînement ; sa taille réduite (562 images) fait varier sensibilité et spécificité d'un epoch à l'autre.
- **Exploration limitée de l'optimisation** : deux architectures comparées avec un seul taux d'apprentissage (10⁻⁴).
- **Erreurs résiduelles** : 25 faux négatifs et 11 faux positifs sur le test.
- **Grad-CAM** : visualisation indicative, pas une explication médicale.
- **Détection des images non radiographiques** : simple heuristique de saturation.
- **Prototype pédagogique** : toute utilisation clinique exigerait des validations indépendantes et le respect du cadre réglementaire.
 
---
 
## 16. Perspectives
 
- Évaluer le modèle sur des jeux de données externes.
- Approfondir l'analyse des faux positifs et des faux négatifs.
- Tester d'autres taux d'apprentissage et d'autres architectures.
- Étudier d'autres méthodes d'explicabilité en complément de Grad-CAM.
- Ajouter des tests d'intégration et des contrôles de sécurité des dépendances dans la CI.
- Mettre en place une supervision, des alertes en cas d'échec, un retour à une version précédente et un déploiement progressif.
- Optimiser la taille de l'image Docker.
 
---
 
## 17. Références
 
- D. S. Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell, 172(5), 2018.
- K. He et al., *Deep Residual Learning for Image Recognition*, CVPR, 2016.
- G. Huang et al., *Densely Connected Convolutional Networks*, CVPR, 2017.
- R. R. Selvaraju et al., *Grad-CAM : Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV, 2017.
- Documentation : [PyTorch](https://pytorch.org/docs/stable/), [Gradio](https://www.gradio.app/docs), [Docker](https://docs.docker.com/), [GitHub Actions](https://docs.github.com/en/actions), [Amazon ECR](https://docs.aws.amazon.com/ecr/), [Amazon EC2](https://docs.aws.amazon.com/ec2/), [AWS Systems Manager](https://docs.aws.amazon.com/systems-manager/).
 
