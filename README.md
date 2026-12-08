# Biosecure — contrôle d'accès par reconnaissance faciale

Projet de réseau de neurones réalisé en **ING4 (S1) à ESIEE-IT**, en groupe.
L'objectif : reconnaître le visage d'une personne devant la caméra d'un téléphone et décider si elle est **« Admis »** (personne autorisée) ou **« NonAdmis »**.

## Ce que contient le dépôt

| Dossier | Contenu |
|---|---|
| `notebooks/` | Les notebooks Jupyter : préparation du jeu de données, extraction des visages, entraînement du CNN, évaluation, conversion TensorFlow Lite (`reseau_neurone_clean.ipynb` est la version propre et commentée) |
| `python/` | Les scripts d'entraînement (`train_*.py`), d'optimisation du seuil, de conversion/quantification TFLite (FaceNet fp16, int8, dynamique) et de test |
| `android/FaceAccessApp/` | L'application Android (Kotlin, CameraX, ML Kit, TensorFlow Lite) qui embarque `face_classifier.tflite` |
| `android/prototype/` | Les premières versions du code Android |
| `docs/` | Notes de correction de l'appli, guide d'installation de l'APK, courbes d'apprentissage. Les images de visages ont été retirées des sorties des notebooks |

## Démarche

1. **Données** : photos des membres du groupe (classe « Admis ») + visages du jeu public *Labeled Faces in the Wild* (classe « NonAdmis »).
2. **Détection des visages** avec Haar Cascade (OpenCV), recadrage et normalisation.
3. **Classification** : CNN Keras avec *data augmentation*, puis approche par **embeddings FaceNet** + distance au centroïde avec un seuil optimisé.
4. **Déploiement mobile** : conversion en TensorFlow Lite, quantification (fp16 / int8) pour réduire la taille du modèle, intégration dans l'application Android.

## Lancer le projet

```bash
pip install -r python/requirements.txt
jupyter notebook notebooks/reseau_neurone_clean.ipynb
```

L'application Android s'ouvre dans Android Studio (`android/FaceAccessApp`), voir `android/FaceAccessApp/README.md`.

## Ce qui n'est pas dans le dépôt

Les photos (visages des membres du groupe et jeu LFW), les fichiers `features*.pickle` (~480 Mo) et les gros modèles sauvegardés (FaceNet, ~95 Mo chacun) ne sont pas versionnés : ce sont des données personnelles ou des fichiers trop lourds pour GitHub. Les notebooks permettent de les régénérer.

**Technos :** Python, TensorFlow/Keras, TensorFlow Lite, OpenCV, FaceNet, Kotlin, Android, CameraX, ML Kit
