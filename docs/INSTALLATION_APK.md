# 📱 Installation de l'application sur Android

## ⚠️ IMPORTANT : Corriger le bug AVANT d'installer

Avant de compiler et installer l'application, **corrigez d'abord le bug** dans `MainActivity.kt` :

### Trouvez ces lignes (environ lignes 113-116) :
```kotlin
val probability = sigmoid(output[0][0])
val result = if (probability > 0.5) "NonAdmis" else "Admis"
```

### Remplacez par :
```kotlin
val logit = output[0][0]
val result = if (logit > 0) "NonAdmis" else "Admis"
val probability = 1.0f / (1.0f + exp(-logit))
val confidence = if (logit > 0) probability else (1 - probability)
```

---

## 🔧 MÉTHODE 1 : Installation directe depuis Android Studio

### Étape 1 : Préparer le téléphone
1. Sur votre téléphone Android :
   - Allez dans `Paramètres` → `À propos du téléphone`
   - Appuyez **7 fois** sur `Numéro de build`
   - Message : "Vous êtes maintenant développeur"

2. Activez le débogage USB :
   - Retour dans `Paramètres` → `Système` → `Options pour les développeurs`
   - Activez `Options pour les développeurs`
   - Activez `Débogage USB`

3. Connectez le téléphone :
   - Branchez le câble USB
   - Autorisez le débogage USB sur l'écran du téléphone

### Étape 2 : Vérifier la connexion
```powershell
# Dans PowerShell ou le Terminal Android Studio
adb devices
```

Vous devriez voir votre téléphone listé :
```
List of devices attached
ABC123XYZ    device
```

### Étape 3 : Installer depuis Android Studio
1. Dans Android Studio, en haut à droite :
   - Sélectionnez votre téléphone dans la liste déroulante
   - Cliquez sur **Run ▶️** (bouton vert Play)

2. L'application se compile et s'installe automatiquement

---

## 📦 MÉTHODE 2 : Générer et installer un APK

### Étape 1 : Générer l'APK

**Option A - Via le menu Android Studio :**
1. `Build` → `Build Bundle(s) / APK(s)` → `Build APK(s)`
2. Attendez la compilation (quelques minutes)
3. Cliquez sur `locate` dans la notification en bas à droite
4. Le fichier `app-debug.apk` s'ouvre dans l'explorateur

**Option B - Via la ligne de commande :**
```powershell
# Dans le dossier du projet Android
cd chemin\vers\votre\projet\android

# Compiler l'APK
.\gradlew assembleDebug

# L'APK sera généré ici :
# app\build\outputs\apk\debug\app-debug.apk
```

### Étape 2 : Transférer l'APK sur le téléphone

**Option 1 - Installation directe via ADB :**
```powershell
adb install app\build\outputs\apk\debug\app-debug.apk
```

**Option 2 - Via USB (copie manuelle) :**
1. Branchez le téléphone en USB
2. Sélectionnez "Transfert de fichiers" sur le téléphone
3. Copiez `app-debug.apk` dans `Téléchargements` du téléphone
4. Sur le téléphone :
   - Ouvrez l'application `Fichiers` ou `Mes fichiers`
   - Allez dans `Téléchargements`
   - Tapez sur `app-debug.apk`
   - Suivez les instructions d'installation

**Option 3 - Via email/cloud :**
1. Envoyez-vous `app-debug.apk` par email
2. Ou uploadez sur Google Drive / OneDrive
3. Ouvrez l'email/fichier sur votre téléphone
4. Téléchargez et installez

### Étape 3 : Autoriser l'installation

Lors de la première installation :
1. Android affichera : "Installer des applications depuis cette source ?"
2. **Autorisez** l'installation depuis Chrome/Gmail/Fichiers
3. Cochez "Autoriser depuis cette source"
4. Retour en arrière et tapez à nouveau sur l'APK
5. Tapez **Installer**

---

## 📂 Vérifier que les fichiers sont inclus

Avant de compiler, assurez-vous que ces fichiers sont dans votre projet :

### 1. Modèle TFLite
```
app/src/main/assets/admis_classifier_compatible.tflite
```

**Comment l'ajouter :**
- Copiez le fichier depuis votre dossier Python
- Collez-le dans `app/src/main/assets/`
- Si le dossier `assets` n'existe pas, créez-le

### 2. Haar Cascade (détection de visages)
```
app/src/main/assets/haarcascade_frontalface_default.xml
```

**Télécharger si manquant :**
```powershell
# Dans PowerShell
$url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
$output = "app\src\main\assets\haarcascade_frontalface_default.xml"
Invoke-WebRequest -Uri $url -OutFile $output
```

### 3. Vérifier dans build.gradle
```gradle
android {
    ...
    sourceSets {
        main {
            assets.srcDirs = ['src/main/assets']
        }
    }
}
```

---

## 🧪 Tester l'application

Une fois installée :

1. **Ouvrez l'application** sur votre téléphone
2. **Autorisez l'accès à la caméra** si demandé
3. **Analysez votre visage**
4. **Résultat attendu :** "Admis" avec ~70% de confiance

Si vous obtenez encore "NonAdmis", c'est que le bug n'a pas été corrigé !

---

## 🔍 Déboguer si ça ne fonctionne pas

### Vérifier les logs en temps réel :
```powershell
# Voir les logs de l'application
adb logcat | Select-String "MainActivity"
```

### Ajouter des logs dans MainActivity.kt :
```kotlin
val logit = output[0][0]
Log.d("FaceClassifier", "Logit reçu: $logit")

val result = if (logit > 0) "NonAdmis" else "Admis"
Log.d("FaceClassifier", "Résultat: $result")
```

---

## 📋 Checklist avant installation

- [ ] Bug corrigé dans MainActivity.kt (logit > 0 au lieu de probability > 0.5)
- [ ] Fichier `admis_classifier_compatible.tflite` dans assets/
- [ ] Fichier `haarcascade_frontalface_default.xml` dans assets/
- [ ] Téléphone en mode développeur
- [ ] Débogage USB activé
- [ ] Application compile sans erreur

---

## ❓ Problèmes courants

### "Device not found" lors de `adb install`
- Vérifiez que le débogage USB est activé
- Débranchez/rebranchez le câble
- Autorisez le débogage sur le téléphone

### "App not installed"
- Désinstallez l'ancienne version si elle existe
- Vérifiez que vous avez assez d'espace sur le téléphone
- Essayez `adb install -r app-debug.apk` pour forcer le remplacement

### "Gradle build failed"
- Vérifiez que tous les fichiers assets sont présents
- Nettoyez le projet : `Build` → `Clean Project`
- Rebuild : `Build` → `Rebuild Project`

### L'app crash au démarrage
- Vérifiez les logs : `adb logcat`
- Assurez-vous que les fichiers .tflite et .xml sont dans assets/
- Vérifiez les permissions dans AndroidManifest.xml

---

## 🎯 Résumé rapide

**Si vous avez Android Studio ET le téléphone connecté :**
```
1. Corrigez le bug dans MainActivity.kt
2. Ajoutez les fichiers .tflite et .xml dans assets/
3. Cliquez sur Run ▶️
```

**Si vous voulez juste un APK à installer :**
```powershell
# Générer l'APK
.\gradlew assembleDebug

# Installer via ADB
adb install app\build\outputs\apk\debug\app-debug.apk

# Ou copiez app-debug.apk sur le téléphone et installez manuellement
```

Besoin d'aide ? Vérifiez les logs avec `adb logcat` !
