"""
Script pour trouver le seuil optimal et régénérer les embeddings
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import numpy as np
import json
import cv2
from PIL import Image

print(f"TensorFlow version: {tf.__version__}")

# Configuration
IMG_SIZE = 160
EMBEDDING_SIZE = 512

BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
DATA_DIR = os.path.join(BASE_DIR, "IAImages")
ADMIS_DIR = os.path.join(DATA_DIR, "Admis")
NON_ADMIS_DIR = os.path.join(DATA_DIR, "NonAdmis")

TFLITE_MODEL = os.path.join(BASE_DIR, "facenet_model.tflite")
OUTPUT_EMBEDDINGS = os.path.join(BASE_DIR, "authorized_embeddings.json")

# Charger le modèle TFLite
print("Chargement du modèle TFLite...")
interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Haar Cascade pour la détection
haar_path = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
face_cascade = cv2.CascadeClassifier(haar_path)

def get_embedding(image_array):
    input_data = np.expand_dims(image_array.astype(np.float32), axis=0)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index'])[0]

def extract_face(image_path):
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            margin = int(0.2 * max(w, h))
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(img.shape[1], x + w + margin)
            y2 = min(img.shape[0], y + h + margin)
            face_img = img[y1:y2, x1:x2]
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            face_img = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
            return face_img.astype(np.float32) / 255.0
        
        # Fallback: image complète
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        return img.astype(np.float32) / 255.0
    except:
        return None

def euclidean_distance(emb1, emb2):
    return np.linalg.norm(np.array(emb1) - np.array(emb2))

# ============================================
# 1. Charger les embeddings existants
# ============================================
print("\n=== Chargement des embeddings existants ===")

with open(OUTPUT_EMBEDDINGS, 'r') as f:
    data = json.load(f)

authorized_embeddings = {}
for name, person_data in data['persons'].items():
    authorized_embeddings[name] = person_data['all_embeddings']
    print(f"  {name}: {len(person_data['all_embeddings'])} embeddings")

# ============================================
# 2. Analyser les distances pour les ADMIS
# ============================================
print("\n=== Analyse des distances (ADMIS) ===")

admis_distances = []

for person_name in os.listdir(ADMIS_DIR):
    person_folder = os.path.join(ADMIS_DIR, person_name)
    if not os.path.isdir(person_folder):
        continue
    
    images = [f for f in os.listdir(person_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:20]
    
    for img_file in images:
        img_path = os.path.join(person_folder, img_file)
        face = extract_face(img_path)
        if face is not None:
            emb = get_embedding(face)
            
            # Trouver la distance minimum avec les embeddings stockés
            best_dist = float('inf')
            for stored_name, stored_embs in authorized_embeddings.items():
                for stored_emb in stored_embs:
                    dist = euclidean_distance(emb, stored_emb)
                    if dist < best_dist:
                        best_dist = dist
            
            admis_distances.append(best_dist)

print(f"  Distances Admis: min={min(admis_distances):.3f}, max={max(admis_distances):.3f}, mean={np.mean(admis_distances):.3f}")

# ============================================
# 3. Analyser les distances pour les NON-ADMIS
# ============================================
print("\n=== Analyse des distances (NON-ADMIS) ===")

non_admis_distances = []
non_admis_files = [f for f in os.listdir(NON_ADMIS_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:100]

for img_file in non_admis_files:
    img_path = os.path.join(NON_ADMIS_DIR, img_file)
    face = extract_face(img_path)
    if face is not None:
        emb = get_embedding(face)
        
        best_dist = float('inf')
        for stored_name, stored_embs in authorized_embeddings.items():
            for stored_emb in stored_embs:
                dist = euclidean_distance(emb, stored_emb)
                if dist < best_dist:
                    best_dist = dist
        
        non_admis_distances.append(best_dist)

print(f"  Distances NonAdmis: min={min(non_admis_distances):.3f}, max={max(non_admis_distances):.3f}, mean={np.mean(non_admis_distances):.3f}")

# ============================================
# 4. Trouver le seuil optimal
# ============================================
print("\n=== Calcul du seuil optimal ===")

# Le seuil doit être entre max(admis) et min(non_admis)
max_admis = max(admis_distances)
min_non_admis = min(non_admis_distances)

print(f"  Max distance Admis: {max_admis:.3f}")
print(f"  Min distance NonAdmis: {min_non_admis:.3f}")

if max_admis < min_non_admis:
    # Bonne séparation - prendre le milieu
    optimal_threshold = (max_admis + min_non_admis) / 2
    print(f"  ✅ Bonne séparation possible!")
else:
    # Chevauchement - être plus strict
    optimal_threshold = np.percentile(admis_distances, 95)
    print(f"  ⚠️ Chevauchement détecté, seuil basé sur 95e percentile des admis")

print(f"\n  🎯 SEUIL OPTIMAL: {optimal_threshold:.3f}")

# Tester ce seuil
correct_admis = sum(1 for d in admis_distances if d < optimal_threshold)
correct_non_admis = sum(1 for d in non_admis_distances if d >= optimal_threshold)

print(f"\n  Test avec seuil {optimal_threshold:.3f}:")
print(f"    Admis correctement acceptés: {correct_admis}/{len(admis_distances)} ({100*correct_admis/len(admis_distances):.1f}%)")
print(f"    NonAdmis correctement refusés: {correct_non_admis}/{len(non_admis_distances)} ({100*correct_non_admis/len(non_admis_distances):.1f}%)")

# ============================================
# 5. Mettre à jour le fichier JSON avec le nouveau seuil
# ============================================
print("\n=== Mise à jour du fichier embeddings ===")

# Utiliser un seuil plus strict
final_threshold = min(optimal_threshold, 0.7)  # Maximum 0.7
print(f"  Seuil final utilisé: {final_threshold:.3f}")

data['threshold'] = final_threshold

with open(OUTPUT_EMBEDDINGS, 'w') as f:
    json.dump(data, f, indent=2)

print(f"  ✅ Fichier mis à jour: {OUTPUT_EMBEDDINGS}")

# Test final
print("\n=== Test final avec le nouveau seuil ===")

correct_admis = sum(1 for d in admis_distances if d < final_threshold)
correct_non_admis = sum(1 for d in non_admis_distances if d >= final_threshold)

print(f"  Admis: {correct_admis}/{len(admis_distances)} ({100*correct_admis/len(admis_distances):.1f}%)")
print(f"  NonAdmis refusés: {correct_non_admis}/{len(non_admis_distances)} ({100*correct_non_admis/len(non_admis_distances):.1f}%)")

print("\n" + "="*70)
print("TERMINÉ - Copiez le fichier dans Android assets")
print("="*70)
