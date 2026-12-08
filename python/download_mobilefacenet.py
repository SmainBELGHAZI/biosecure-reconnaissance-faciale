"""
Téléchargement et utilisation d'un modèle FaceNet TFLite pré-entraîné
=====================================================================
Nous utilisons un modèle MobileFaceNet ou FaceNet optimisé pour mobile
disponible publiquement.
"""

import os
import json
import numpy as np
import cv2
import urllib.request
import shutil
import tensorflow as tf

print("=" * 60)
print("TÉLÉCHARGEMENT DU MODÈLE FACENET TFLITE PRÉ-ENTRAÎNÉ")
print("=" * 60)

BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
ASSETS_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\FaceAccessApp\app\src\main\assets"

# 1. Télécharger un modèle FaceNet TFLite pré-entraîné
print("\n1. Téléchargement du modèle MobileFaceNet TFLite...")

# URL d'un modèle MobileFaceNet optimisé pour mobile
# Source: https://github.com/sirius-ai/MobileFaceNet_TF
# Alternative: FaceNet de Google
FACENET_URL = "https://github.com/nicholasren/mobilefacenet-android/raw/master/app/src/main/assets/MobileFaceNet.tflite"

tflite_path = os.path.join(BASE_DIR, "mobilefacenet.tflite")

try:
    print(f"   Téléchargement depuis {FACENET_URL}...")
    urllib.request.urlretrieve(FACENET_URL, tflite_path)
    print(f"   ✅ Téléchargé: {tflite_path}")
    print(f"   📦 Taille: {os.path.getsize(tflite_path) / 1024 / 1024:.2f} MB")
except Exception as e:
    print(f"   ❌ Erreur de téléchargement: {e}")
    print("   Utilisation d'une approche alternative...")

# 2. Vérifier le modèle
print("\n2. Vérification du modèle TFLite...")
try:
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"   Input: {input_details[0]['shape']} {input_details[0]['dtype']}")
    print(f"   Output: {output_details[0]['shape']} {output_details[0]['dtype']}")
    
    INPUT_SIZE = input_details[0]['shape'][1]  # Généralement 112 ou 160
    EMBEDDING_SIZE = output_details[0]['shape'][1]  # Généralement 128 ou 192
    
    print(f"   ✅ Input size: {INPUT_SIZE}x{INPUT_SIZE}")
    print(f"   ✅ Embedding size: {EMBEDDING_SIZE}")
    
except Exception as e:
    print(f"   ❌ Erreur: {e}")
    raise

# 3. Générer les embeddings pour les personnes autorisées
print("\n3. Génération des embeddings pour les personnes autorisées...")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def preprocess_face(image_path, size=112):
    """Prétraite une image pour MobileFaceNet"""
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) == 0:
        face_img = img_rgb
    else:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        margin = int(0.2 * max(w, h))
        x1, y1 = max(0, x - margin), max(0, y - margin)
        x2, y2 = min(img_rgb.shape[1], x + w + margin), min(img_rgb.shape[0], y + h + margin)
        face_img = img_rgb[y1:y2, x1:x2]
    
    face_img = cv2.resize(face_img, (size, size))
    return face_img

def get_embedding(face_img, interpreter, input_details, output_details):
    """Obtient l'embedding pour un visage"""
    # Préparer l'entrée (normalisation selon le modèle)
    face_input = face_img.astype(np.float32)
    
    # MobileFaceNet attend des valeurs dans [-1, 1]
    face_input = (face_input - 127.5) / 127.5
    
    face_input = np.expand_dims(face_input, axis=0)
    
    interpreter.set_tensor(input_details[0]['index'], face_input)
    interpreter.invoke()
    embedding = interpreter.get_tensor(output_details[0]['index'])[0]
    
    # Normaliser L2
    embedding = embedding / np.linalg.norm(embedding)
    return embedding

# Générer les embeddings
authorized_embeddings = {}

for person_name in os.listdir(ADMIS_DIR):
    person_dir = os.path.join(ADMIS_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue
    
    print(f"\n   Traitement de {person_name}...")
    person_embeddings = []
    
    count = 0
    for img_file in os.listdir(person_dir):
        if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            continue
        
        img_path = os.path.join(person_dir, img_file)
        face_img = preprocess_face(img_path, size=INPUT_SIZE)
        
        if face_img is not None:
            embedding = get_embedding(face_img, interpreter, input_details, output_details)
            person_embeddings.append(embedding.tolist())
            count += 1
    
    if person_embeddings:
        authorized_embeddings[person_name] = person_embeddings
        print(f"   ✅ {person_name}: {len(person_embeddings)} embeddings générés")

# 4. Sauvegarder les embeddings
print("\n4. Sauvegarde des embeddings...")

# Version complète
embeddings_full_path = os.path.join(BASE_DIR, "mobilefacenet_embeddings.json")
with open(embeddings_full_path, 'w') as f:
    json.dump(authorized_embeddings, f)
print(f"   💾 Embeddings complets: {embeddings_full_path}")
print(f"   📦 Taille: {os.path.getsize(embeddings_full_path) / 1024:.2f} KB")

# Version centroïdes (plus légère)
centroids = {}
for person_name, embeddings in authorized_embeddings.items():
    centroid = np.mean(embeddings, axis=0)
    centroid = centroid / np.linalg.norm(centroid)
    centroids[person_name] = centroid.tolist()

centroids_path = os.path.join(BASE_DIR, "mobilefacenet_centroids.json")
with open(centroids_path, 'w') as f:
    json.dump(centroids, f)
print(f"   💾 Centroïdes: {centroids_path}")
print(f"   📦 Taille: {os.path.getsize(centroids_path) / 1024:.2f} KB")

# 5. Tester la discrimination
print("\n5. Test de discrimination...")

# Test intra-personne
print("\n   📊 Distances INTRA-PERSONNE (même personne):")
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

# Test inter-personnes
print("\n   📊 Distances INTER-PERSONNES (personnes différentes):")
person_names = list(centroids.keys())
for i in range(len(person_names)):
    for j in range(i+1, len(person_names)):
        dist = np.linalg.norm(np.array(centroids[person_names[i]]) - np.array(centroids[person_names[j]]))
        print(f"      {person_names[i]} <-> {person_names[j]}: {dist:.3f}")

# Test avec des NonAdmis
print("\n   📊 Distances avec des INCONNUS:")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")
unknown_distances = []

for img_file in os.listdir(NON_ADMIS_DIR)[:10]:
    img_path = os.path.join(NON_ADMIS_DIR, img_file)
    if not os.path.isfile(img_path):
        continue
    
    face_img = preprocess_face(img_path, size=INPUT_SIZE)
    if face_img is None:
        continue
    
    embedding = get_embedding(face_img, interpreter, input_details, output_details)
    
    min_dist = float('inf')
    closest_person = None
    for person_name, centroid in centroids.items():
        dist = np.linalg.norm(embedding - np.array(centroid))
        if dist < min_dist:
            min_dist = dist
            closest_person = person_name
    
    unknown_distances.append(min_dist)
    print(f"      {img_file}: distance={min_dist:.3f} (plus proche: {closest_person})")

if unknown_distances:
    print(f"\n   📈 Résumé NonAdmis: min={min(unknown_distances):.3f}, max={max(unknown_distances):.3f}, mean={np.mean(unknown_distances):.3f}")

# 6. Déterminer le seuil optimal
print("\n6. Détermination du seuil optimal...")

# Distances des personnes autorisées (vers leur propre centroïde)
admis_distances = []
for person_name, embeddings in authorized_embeddings.items():
    centroid = np.array(centroids[person_name])
    for emb in embeddings[:20]:  # Limiter pour performance
        dist = np.linalg.norm(np.array(emb) - centroid)
        admis_distances.append(dist)

print(f"   Distances Admis: min={min(admis_distances):.3f}, max={max(admis_distances):.3f}, mean={np.mean(admis_distances):.3f}")
print(f"   Distances NonAdmis: min={min(unknown_distances):.3f}, max={max(unknown_distances):.3f}, mean={np.mean(unknown_distances):.3f}")

# Vérifier s'il y a séparation
max_admis = max(admis_distances)
min_nonadmis = min(unknown_distances)

if max_admis < min_nonadmis:
    optimal_threshold = (max_admis + min_nonadmis) / 2
    print(f"\n   ✅ BONNE SÉPARATION!")
    print(f"   📊 Seuil optimal: {optimal_threshold:.3f}")
    print(f"   (Entre {max_admis:.3f} et {min_nonadmis:.3f})")
else:
    print(f"\n   ⚠️ Chevauchement détecté")
    optimal_threshold = np.mean([max_admis, min_nonadmis])
    print(f"   📊 Seuil suggéré: {optimal_threshold:.3f}")

# 7. Copier vers assets Android
print("\n7. Copie vers les assets Android...")

shutil.copy(tflite_path, os.path.join(ASSETS_DIR, "mobilefacenet.tflite"))
print(f"   ✅ mobilefacenet.tflite copié")

shutil.copy(centroids_path, os.path.join(ASSETS_DIR, "mobilefacenet_centroids.json"))
print(f"   ✅ mobilefacenet_centroids.json copié")

# Sauvegarder le seuil et la config
config = {
    "threshold": optimal_threshold,
    "input_size": INPUT_SIZE,
    "embedding_size": EMBEDDING_SIZE,
    "persons": list(centroids.keys())
}
config_path = os.path.join(ASSETS_DIR, "facenet_config.json")
with open(config_path, 'w') as f:
    json.dump(config, f, indent=2)
print(f"   ✅ facenet_config.json copié")

print("\n" + "=" * 60)
print("RÉSUMÉ")
print("=" * 60)
print(f"""
Fichiers créés dans assets:
  1. mobilefacenet.tflite ({os.path.getsize(tflite_path) / 1024:.2f} KB)
  2. mobilefacenet_centroids.json ({os.path.getsize(centroids_path) / 1024:.2f} KB)
  3. facenet_config.json

Configuration:
  - Input: {INPUT_SIZE}x{INPUT_SIZE}x3
  - Embedding: {EMBEDDING_SIZE} dimensions
  - Seuil: {optimal_threshold:.3f}
  - Personnes: {', '.join(centroids.keys())}
""")
