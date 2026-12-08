# Face Access App - Android

## Description
Application Android de contrôle d'accès biométrique utilisant la reconnaissance faciale avec TensorFlow Lite.

L'application utilise le modèle `face_classifier.tflite` entraîné avec le notebook Python pour classifier les visages en "Admis" ou "NonAdmis".

## Fonctionnalités
- 📷 Capture en temps réel avec la caméra frontale
- 🔍 Détection de visages avec ML Kit
- 🤖 Classification IA avec TensorFlow Lite
- ✅ Affichage du résultat (Admis/NonAdmis) avec confiance

## Installation

### Prérequis
- Android Studio Arctic Fox ou supérieur
- JDK 17
- Android SDK 34
- Un appareil Android avec API 24+ (Android 7.0)

### Étapes

1. **Ouvrir le projet dans Android Studio**
   ```
   File → Open → Sélectionner le dossier FaceAccessApp
   ```

2. **Copier le modèle TFLite**
   
   ⚠️ **IMPORTANT**: Copiez le fichier `face_classifier.tflite` généré par le notebook dans:
   ```
   FaceAccessApp/app/src/main/assets/face_classifier.tflite
   ```
   
   Le fichier se trouve dans le dossier du notebook après l'entraînement:
   ```
   projet_reseau_de_neurone/face_classifier.tflite
   ```

3. **Synchroniser Gradle**
   - Cliquez sur "Sync Now" quand Android Studio le propose
   - Ou: File → Sync Project with Gradle Files

4. **Compiler et exécuter**
   - Connectez votre téléphone Android en mode développeur
   - Ou utilisez un émulateur avec caméra
   - Cliquez sur Run (▶️) ou Shift+F10

## Architecture

```
FaceAccessApp/
├── app/
│   ├── src/main/
│   │   ├── assets/
│   │   │   └── face_classifier.tflite  ← COPIER ICI
│   │   ├── java/com/biosecure/faceaccessapp/
│   │   │   ├── MainActivity.kt         ← Activité principale (caméra + UI)
│   │   │   └── FaceClassifier.kt       ← Classe TFLite
│   │   ├── res/
│   │   │   ├── layout/activity_main.xml
│   │   │   ├── values/colors.xml
│   │   │   ├── values/strings.xml
│   │   │   └── drawable/...
│   │   └── AndroidManifest.xml
│   └── build.gradle.kts
├── build.gradle.kts
├── settings.gradle.kts
└── README.md
```

## Fonctionnement du modèle

### Entrée
- Image: 160×160 pixels
- Format: RGB normalisé (pixels / 255.0)
- Type: Float32

### Sortie
- Un seul logit (valeur float)
- **logit > 0** → NonAdmis (accès refusé)
- **logit < 0** → Admis (accès autorisé)

### Pipeline
1. **Capture** : CameraX capture une image
2. **Détection** : ML Kit détecte les visages
3. **Extraction** : Le plus grand visage est extrait avec 20% de marge
4. **Prétraitement** : Redimensionnement à 160×160 et normalisation
5. **Inférence** : TFLite exécute le modèle
6. **Affichage** : Résultat affiché à l'utilisateur

## Dépendances principales

- **CameraX 1.3.1** : Gestion de la caméra
- **TensorFlow Lite 2.14.0** : Inférence du modèle
- **ML Kit Face Detection 16.1.5** : Détection de visages
- **Material Design 3** : Interface utilisateur

## Sécurité

⚠️ **Important pour un système de contrôle d'accès réel** :
- Cette application est une démonstration
- Pour un système de production, ajoutez :
  - Vérification anti-spoofing (détection de photo/vidéo)
  - Chiffrement des données
  - Journalisation des accès
  - Authentification multi-facteur

## Dépannage

### "Modèle non trouvé"
- Vérifiez que `face_classifier.tflite` est dans `app/src/main/assets/`
- Nettoyez et reconstruisez le projet: Build → Clean Project

### "Permission caméra refusée"
- Allez dans Paramètres → Applications → Face Access → Permissions → Caméra

### "Aucun visage détecté"
- Assurez-vous d'avoir un bon éclairage
- Centrez votre visage dans l'ovale
- Gardez une distance raisonnable (30-50 cm)

## Licence
Projet éducatif - ING4 Biosecure
