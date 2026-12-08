# ⚠️ IMPORTANT: Copiez votre fichier face_classifier.tflite ici

Ce dossier doit contenir le fichier `face_classifier.tflite` généré par votre notebook.

## Comment obtenir le fichier:

1. Exécutez le notebook `reseau_neurone_clean.ipynb` complètement
2. Le fichier `face_classifier.tflite` sera généré dans le même dossier que le notebook
3. Copiez ce fichier dans ce dossier (`app/src/main/assets/`)

## Commande pour copier (depuis PowerShell):

```powershell
Copy-Item "chemin/vers/projet_reseau_de_neurone/face_classifier.tflite" -Destination "chemin/vers/FaceAccessApp/app/src/main/assets/"
```

Sans ce fichier, l'application ne fonctionnera pas!
