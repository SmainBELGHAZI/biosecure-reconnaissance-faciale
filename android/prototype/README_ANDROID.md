# 📱 Guide d'Installation - Application Android

## 📋 Prérequis

- Android Studio (version Arctic Fox ou plus récente)
- SDK Android minimum: API 24 (Android 7.0)
- Un appareil Android physique (recommandé) ou émulateur

---

## 🚀 Étapes d'Installation

### **1. Créer un Nouveau Projet**

1. Ouvrez **Android Studio**
2. Sélectionnez **"New Project"**
3. Choisissez **"Empty Activity"**
4. Configurez:
   - Name: `FaceClassifier`
   - Package name: `com.example.faceclassifier`
   - Language: **Kotlin**
   - Minimum SDK: **API 24**

---

### **2. Configuration du Projet**

#### 2.1 Remplacer `build.gradle` (Module: app)

Copiez le contenu du fichier `build.gradle` fourni dans:
```
app/build.gradle
```

#### 2.2 Remplacer `AndroidManifest.xml`

Copiez le contenu dans:
```
app/src/main/AndroidManifest.xml
```

#### 2.3 Remplacer `activity_main.xml`

Copiez le contenu dans:
```
app/src/main/res/layout/activity_main.xml
```

---

### **3. Ajouter les Fichiers Kotlin**

Créez les fichiers suivants dans:
```
app/src/main/java/com/example/faceclassifier/
```

1. **`FaceDetector.kt`** - Détection de visages
2. **`FaceClassifier.kt`** - Classification avec TensorFlow Lite
3. **`MainActivity.kt`** - Interface principale

---

### **4. Ajouter les Assets**

#### 4.1 Créer le dossier assets

Si le dossier n'existe pas:
```
app/src/main/assets/
```

#### 4.2 Ajouter les fichiers requis

Copiez ces deux fichiers dans le dossier `assets/`:

1. **`face_classifier.tflite`**
   - Généré par le notebook Python
   - Modèle TensorFlow Lite

2. **`haarcascade_frontalface_default.xml`**
   - Téléchargez depuis: https://github.com/opencv/opencv/blob/master/data/haarcascades/haarcascade_frontalface_default.xml
   - Ou copiez depuis le dossier `models/` du projet Python

---

### **5. Synchroniser Gradle**

1. Dans Android Studio, cliquez sur **"Sync Now"** (bannière en haut)
2. Attendez que toutes les dépendances soient téléchargées

Si erreur:
- Vérifiez votre connexion internet
- Mettez à jour Android Studio
- File → Invalidate Caches / Restart

---

### **6. Configurer l'Appareil**

#### Option A: Appareil Physique (Recommandé)

1. Activez le **Mode Développeur** sur votre téléphone:
   - Paramètres → À propos du téléphone
   - Appuyez 7 fois sur "Numéro de build"

2. Activez le **Débogage USB**:
   - Paramètres → Options pour les développeurs
   - Activer "Débogage USB"

3. Connectez votre téléphone à l'ordinateur via USB

#### Option B: Émulateur

1. Tools → AVD Manager
2. Create Virtual Device
3. Choisir un appareil avec caméra (Pixel 4+)
4. System Image: Android 10+ (API 29+)

---

### **7. Compiler et Exécuter**

1. Cliquez sur le bouton **▶️ Run** (ou Shift+F10)
2. Sélectionnez votre appareil
3. Attendez la compilation et l'installation

---

## ✅ Utilisation de l'Application

### Interface

```
┌─────────────────────────────┐
│  Reconnaissance Faciale     │
│                             │
│  ┌───────────────────┐     │
│  │   Aperçu Caméra   │     │
│  │                   │     │
│  └───────────────────┘     │
│                             │
│      ┌─────────┐            │
│      │ Visage  │            │
│      └─────────┘            │
│                             │
│       En attente...         │
│           0%                │
│       Logit: 0.0            │
│                             │
│    [   Analyser   ]         │
└─────────────────────────────┘
```

### Étapes

1. **Accordez les permissions** caméra (première utilisation)
2. **Positionnez votre visage** devant la caméra frontale
3. **Appuyez sur "Analyser"**
4. **Résultat affiché**:
   - ✅ **"Admis"** en vert → Accès autorisé
   - 🚫 **"NonAdmis"** en rouge → Accès refusé

---

## 🔧 Dépannage

### Problème: "Aucun visage détecté"

**Solutions:**
- Assurez-vous que votre visage est bien éclairé
- Positionnez-vous face à la caméra
- Reculez ou rapprochez-vous légèrement
- Évitez les reflets sur les lunettes

### Problème: "Erreur d'initialisation OpenCV"

**Solutions:**
- Vérifiez que `haarcascade_frontalface_default.xml` est bien dans `assets/`
- Clean Project: Build → Clean Project
- Rebuild Project: Build → Rebuild Project

### Problème: "Modèle de classification non chargé"

**Solutions:**
- Vérifiez que `face_classifier.tflite` est bien dans `assets/`
- Vérifiez la taille du fichier (doit être ~3-4 MB)
- Régénérez le modèle avec le notebook Python

### Problème: Résultat incorrect

**Causes possibles:**
1. Modèle non entraîné sur vos photos
2. Conditions d'éclairage différentes
3. Angle de la caméra différent

**Solutions:**
- Ré-entraînez le modèle avec plus de vos photos
- Variez les conditions d'éclairage dans le dataset
- Augmentez le nombre d'epochs dans l'entraînement

---

## 📊 Comprendre les Résultats

### Logit
- **Valeur négative** (ex: -2.5) → Forte probabilité **"Admis"**
- **Proche de 0** (ex: -0.1 ou 0.1) → Incertitude
- **Valeur positive** (ex: 2.5) → Forte probabilité **"NonAdmis"**

### Confiance
- **90-100%** → Très sûr
- **70-90%** → Assez sûr
- **50-70%** → Incertain (à éviter)

---

## 📁 Structure du Projet Final

```
app/
├── src/
│   └── main/
│       ├── assets/
│       │   ├── face_classifier.tflite
│       │   └── haarcascade_frontalface_default.xml
│       ├── java/com/example/faceclassifier/
│       │   ├── MainActivity.kt
│       │   ├── FaceDetector.kt
│       │   └── FaceClassifier.kt
│       ├── res/
│       │   └── layout/
│       │       └── activity_main.xml
│       └── AndroidManifest.xml
└── build.gradle
```

---

## 🎯 Points Clés

### ✅ Ce qui DOIT être fait:

1. **Extraction de visage** avec Haar Cascade avant classification
2. **Normalisation** des pixels (÷255)
3. **Redimensionnement** à 160x160 pixels
4. **Classification basée sur logit**: > 0 → NonAdmis, < 0 → Admis

### ❌ Erreurs à éviter:

1. ❌ Ne pas extraire le visage (envoyer l'image complète)
2. ❌ Oublier la normalisation
3. ❌ Utiliser probability > 0.5 au lieu de logit > 0
4. ❌ Confondre BGR et RGB

---

## 🔐 Sécurité

### Recommandations:

- N'utilisez pas cette app pour des décisions critiques sans validation humaine
- Testez avec de nombreuses personnes différentes
- Surveillez les faux positifs (NonAdmis → Admis)
- Mettez à jour le modèle régulièrement

---

## 📞 Support

En cas de problème:

1. Vérifiez que tous les fichiers sont bien copiés
2. Clean et Rebuild le projet
3. Vérifiez les logs dans Logcat
4. Testez sur un appareil physique (pas émulateur)

---

## ✨ Améliorations Possibles

- [ ] Ajouter une base de données locale pour stocker les résultats
- [ ] Implémenter un système de logs
- [ ] Ajouter une détection en temps réel (sans bouton)
- [ ] Améliorer l'UI avec Material Design 3
- [ ] Ajouter un feedback sonore
- [ ] Implémenter un mode nuit

---

**✅ Votre application est prête à l'emploi!**
