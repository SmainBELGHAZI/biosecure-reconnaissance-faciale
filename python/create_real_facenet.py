"""
Création d'un système de reconnaissance faciale avec le VRAI FaceNet
====================================================================
Ce script utilise keras-facenet qui est un modèle pré-entraîné sur des millions
de visages (VGGFace2/MS-Celeb-1M), contrairement à MobileNetV2 qui est entraîné
sur ImageNet (objets, animaux, etc.)

Le modèle FaceNet produit des embeddings de 512 dimensions où:
- Les visages de la MÊME personne sont PROCHES (distance < 0.6)
- Les visages de personnes DIFFÉRENTES sont ÉLOIGNÉS (distance > 1.0)
"""

import os
import json
import numpy as np
from PIL import Image
import cv2
import tensorflow as tf
from keras_facenet import FaceNet

print("=" * 60)
print("CRÉATION DU SYSTÈME FACENET RÉEL")
print("=" * 60)

# Vérifier version TensorFlow
print(f"\nTensorFlow version: {tf.__version__}")

# Charger le modèle FaceNet pré-entraîné
print("\n1. Chargement du modèle FaceNet pré-entraîné...")
print("   (Téléchargement automatique si nécessaire)")
embedder = FaceNet()
print("   ✅ Modèle FaceNet chargé!")
print(f"   - Input shape: {embedder.model.input_shape}")
print(f"   - Output shape: {embedder.model.output_shape}")

# Le modèle FaceNet attend des images 160x160x3
INPUT_SIZE = 160

# Chemins
BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")
OUTPUT_DIR = BASE_DIR

# Charger le détecteur de visages Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def preprocess_face(image_path):
    """Prétraite une image pour FaceNet: détecte le visage et redimensionne à 160x160"""
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # Convertir en RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Détecter les visages
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) == 0:
        # Si pas de visage détecté, utiliser l'image entière
        face_img = img_rgb
    else:
        # Prendre le plus grand visage
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        # Ajouter une marge
        margin = int(0.2 * max(w, h))
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(img_rgb.shape[1], x + w + margin)
        y2 = min(img_rgb.shape[0], y + h + margin)
        face_img = img_rgb[y1:y2, x1:x2]
    
    # Redimensionner à 160x160
    face_img = cv2.resize(face_img, (INPUT_SIZE, INPUT_SIZE))
    
    return face_img

def get_embedding(face_img):
    """Obtient l'embedding FaceNet pour un visage"""
    # FaceNet attend un batch avec des valeurs [0, 255]
    face_batch = np.expand_dims(face_img, axis=0)
    embedding = embedder.embeddings(face_batch)[0]
    return embedding

# 2. Générer les embeddings pour chaque personne autorisée
print("\n2. Génération des embeddings pour les personnes autorisées...")

authorized_embeddings = {}

for person_name in os.listdir(ADMIS_DIR):
    person_dir = os.path.join(ADMIS_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue
    
    print(f"\n   Traitement de {person_name}...")
    person_embeddings = []
    
    for img_file in os.listdir(person_dir):
        if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            continue
        
        img_path = os.path.join(person_dir, img_file)
        face_img = preprocess_face(img_path)
        
        if face_img is not None:
            embedding = get_embedding(face_img)
            person_embeddings.append(embedding.tolist())
    
    if person_embeddings:
        authorized_embeddings[person_name] = person_embeddings
        print(f"   ✅ {person_name}: {len(person_embeddings)} embeddings générés")

# Sauvegarder les embeddings
embeddings_path = os.path.join(OUTPUT_DIR, "facenet_embeddings.json")
with open(embeddings_path, 'w') as f:
    json.dump(authorized_embeddings, f)
print(f"\n   💾 Embeddings sauvegardés: {embeddings_path}")
print(f"   📦 Taille: {os.path.getsize(embeddings_path) / 1024 / 1024:.2f} MB")

# 3. Tester la discrimination
print("\n3. Test de discrimination des embeddings...")

# Calculer l'embedding moyen par personne
person_centroids = {}
for person_name, embeddings in authorized_embeddings.items():
    centroid = np.mean(embeddings, axis=0)
    person_centroids[person_name] = centroid

# Test intra-personne (même personne)
print("\n   📊 Distances INTRA-PERSONNE (même personne, devrait être < 0.6):")
for person_name, embeddings in authorized_embeddings.items():
    if len(embeddings) < 2:
        continue
    distances = []
    for i in range(min(10, len(embeddings))):
        for j in range(i+1, min(10, len(embeddings))):
            dist = np.linalg.norm(np.array(embeddings[i]) - np.array(embeddings[j]))
            distances.append(dist)
    if distances:
        print(f"      {person_name}: min={min(distances):.3f}, max={max(distances):.3f}, mean={np.mean(distances):.3f}")

# Test inter-personne (personnes différentes)
print("\n   📊 Distances INTER-PERSONNES (personnes différentes, devrait être > 1.0):")
person_names = list(person_centroids.keys())
for i in range(len(person_names)):
    for j in range(i+1, len(person_names)):
        dist = np.linalg.norm(person_centroids[person_names[i]] - person_centroids[person_names[j]])
        print(f"      {person_names[i]} <-> {person_names[j]}: {dist:.3f}")

# Test avec des images NonAdmis
print("\n   📊 Distances avec des INCONNUS (devrait être > 1.0):")
unknown_distances = []
for img_file in os.listdir(NON_ADMIS_DIR)[:10]:  # Limiter à 10 images
    img_path = os.path.join(NON_ADMIS_DIR, img_file)
    if not os.path.isfile(img_path):
        continue
    
    face_img = preprocess_face(img_path)
    if face_img is None:
        continue
    
    embedding = get_embedding(face_img)
    
    # Trouver la distance minimale avec les personnes autorisées
    min_dist = float('inf')
    closest_person = None
    for person_name, centroid in person_centroids.items():
        dist = np.linalg.norm(embedding - centroid)
        if dist < min_dist:
            min_dist = dist
            closest_person = person_name
    
    unknown_distances.append(min_dist)
    print(f"      {img_file}: distance={min_dist:.3f} (plus proche: {closest_person})")

if unknown_distances:
    print(f"\n   📈 Résumé NonAdmis: min={min(unknown_distances):.3f}, max={max(unknown_distances):.3f}, mean={np.mean(unknown_distances):.3f}")

# 4. Convertir le modèle FaceNet en TFLite
print("\n4. Conversion du modèle FaceNet en TFLite (compatible TFLite 2.14)...")

# Récupérer le modèle Keras sous-jacent
keras_model = embedder.model

# Sauvegarder en SavedModel d'abord
saved_model_path = os.path.join(OUTPUT_DIR, "facenet_saved_model")
keras_model.save(saved_model_path)
print(f"   💾 SavedModel sauvegardé: {saved_model_path}")

# Convertir en TFLite
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS
]
converter._experimental_lower_tensor_list_ops = False

tflite_model = converter.convert()

# Sauvegarder le modèle TFLite
tflite_path = os.path.join(OUTPUT_DIR, "facenet_real.tflite")
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

print(f"   ✅ Modèle TFLite sauvegardé: {tflite_path}")
print(f"   📦 Taille: {os.path.getsize(tflite_path) / 1024 / 1024:.2f} MB")

# 5. Vérifier le modèle TFLite
print("\n5. Vérification du modèle TFLite...")
interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"   Input: {input_details[0]['shape']} {input_details[0]['dtype']}")
print(f"   Output: {output_details[0]['shape']} {output_details[0]['dtype']}")

# Test avec une image
test_img_path = os.path.join(ADMIS_DIR, "Smain", os.listdir(os.path.join(ADMIS_DIR, "Smain"))[0])
test_face = preprocess_face(test_img_path)
test_input = np.expand_dims(test_face.astype(np.float32), axis=0)

interpreter.set_tensor(input_details[0]['index'], test_input)
interpreter.invoke()
tflite_output = interpreter.get_tensor(output_details[0]['index'])[0]

print(f"   ✅ Test réussi! Embedding shape: {tflite_output.shape}")

print("\n" + "=" * 60)
print("RÉSUMÉ")
print("=" * 60)
print(f"""
Fichiers créés:
  1. facenet_real.tflite     - Modèle FaceNet réel ({os.path.getsize(tflite_path) / 1024 / 1024:.2f} MB)
  2. facenet_embeddings.json - Embeddings des personnes autorisées

Pour Android:
  1. Copiez facenet_real.tflite dans app/src/main/assets/
  2. Copiez facenet_embeddings.json dans app/src/main/assets/
  3. Mettez à jour FaceClassifier.kt pour utiliser ces fichiers

Seuils recommandés:
  - Distance < 0.8 : Même personne (ADMIS)
  - Distance >= 0.8 : Personne différente (REFUSÉ)
""")
