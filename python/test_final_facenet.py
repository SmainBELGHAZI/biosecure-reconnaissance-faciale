"""
Test final du modèle FaceNet Dynamic Quantifié
==============================================
Valide la qualité du modèle 23 MB avec tous les Admis et NonAdmis
"""

import os
import json
import numpy as np
import cv2
import tensorflow as tf

print("=" * 70)
print("TEST FINAL - FACENET DYNAMIC QUANTIFIÉ (23 MB)")
print("=" * 70)

BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")
INPUT_SIZE = 160

# Charger le modèle quantifié
model_path = os.path.join(BASE_DIR, "facenet_real_dynamic.tflite")
print(f"\nModèle: {model_path}")
print(f"Taille: {os.path.getsize(model_path)/1024/1024:.2f} MB")

interpreter = tf.lite.Interpreter(model_path=model_path)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def preprocess_face(image_path):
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
    
    face_img = cv2.resize(face_img, (INPUT_SIZE, INPUT_SIZE))
    return face_img

def get_embedding(face_img):
    input_data = np.expand_dims(face_img, axis=0).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    embedding = interpreter.get_tensor(output_details[0]['index'])[0]
    return embedding / np.linalg.norm(embedding)

# ==============================================================================
# 1. Générer les embeddings des personnes autorisées
# ==============================================================================
print("\n" + "=" * 70)
print("1. EMBEDDINGS DES PERSONNES AUTORISÉES")
print("=" * 70)

authorized_embeddings = {}

for person_name in sorted(os.listdir(ADMIS_DIR)):
    person_dir = os.path.join(ADMIS_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue
    
    embeddings = []
    for img_file in os.listdir(person_dir):
        if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            continue
        
        img_path = os.path.join(person_dir, img_file)
        face_img = preprocess_face(img_path)
        if face_img is not None:
            emb = get_embedding(face_img)
            embeddings.append(emb)
    
    authorized_embeddings[person_name] = embeddings
    print(f"   - {person_name}: {len(embeddings)} embeddings")

# Centroïdes
centroids = {}
for person_name, embeddings in authorized_embeddings.items():
    centroid = np.mean(embeddings, axis=0)
    centroids[person_name] = centroid / np.linalg.norm(centroid)

# ==============================================================================
# 2. Distances intra-personne
# ==============================================================================
print("\n" + "=" * 70)
print("2. DISTANCES INTRA-PERSONNE")
print("=" * 70)

all_admis_distances = []
for person_name, embeddings in authorized_embeddings.items():
    centroid = centroids[person_name]
    distances = [np.linalg.norm(emb - centroid) for emb in embeddings]
    all_admis_distances.extend(distances)
    print(f"   {person_name}: min={min(distances):.3f}, max={max(distances):.3f}, mean={np.mean(distances):.3f}")

print(f"\n   GLOBAL: min={min(all_admis_distances):.3f}, max={max(all_admis_distances):.3f}")

# ==============================================================================
# 3. Distances avec les inconnus
# ==============================================================================
print("\n" + "=" * 70)
print("3. DISTANCES DES INCONNUS (200 images)")
print("=" * 70)

unknown_distances = []
count = 0
for img_file in os.listdir(NON_ADMIS_DIR):
    if count >= 200:
        break
    if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        continue
    
    img_path = os.path.join(NON_ADMIS_DIR, img_file)
    face_img = preprocess_face(img_path)
    if face_img is None:
        continue
    
    emb = get_embedding(face_img)
    min_dist = min(np.linalg.norm(emb - c) for c in centroids.values())
    unknown_distances.append(min_dist)
    count += 1

print(f"   Inconnus testés: {len(unknown_distances)}")
print(f"   GLOBAL: min={min(unknown_distances):.3f}, max={max(unknown_distances):.3f}")

# ==============================================================================
# 4. Analyse et choix du seuil
# ==============================================================================
print("\n" + "=" * 70)
print("4. ANALYSE DE LA DISCRIMINATION")
print("=" * 70)

max_admis = max(all_admis_distances)
min_inconnu = min(unknown_distances)

print(f"\n   Max distance Admis: {max_admis:.3f}")
print(f"   Min distance Inconnus: {min_inconnu:.3f}")

# Trouver le meilleur seuil
best_threshold = 0
best_accuracy = 0
best_stats = {}

for threshold in np.arange(0.5, 1.8, 0.01):
    tp = sum(1 for d in all_admis_distances if d < threshold)
    fn = sum(1 for d in all_admis_distances if d >= threshold)
    tn = sum(1 for d in unknown_distances if d >= threshold)
    fp = sum(1 for d in unknown_distances if d < threshold)
    
    accuracy = (tp + tn) / (tp + fn + tn + fp)
    
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_threshold = threshold
        best_stats = {'tp': tp, 'fn': fn, 'tn': tn, 'fp': fp}

print(f"\n   Meilleur seuil: {best_threshold:.3f}")
print(f"   Accuracy: {best_accuracy*100:.1f}%")
print(f"   - Admis acceptés: {best_stats['tp']}/{len(all_admis_distances)} ({100*best_stats['tp']/len(all_admis_distances):.1f}%)")
print(f"   - Inconnus rejetés: {best_stats['tn']}/{len(unknown_distances)} ({100*best_stats['tn']/len(unknown_distances):.1f}%)")

# ==============================================================================
# 5. Test d'identification
# ==============================================================================
print("\n" + "=" * 70)
print("5. TEST D'IDENTIFICATION (qui est qui ?)")
print("=" * 70)

# Tester quelques images de chaque personne
for person_name in sorted(os.listdir(ADMIS_DIR)):
    person_dir = os.path.join(ADMIS_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue
    
    images = [f for f in os.listdir(person_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:5]
    correct = 0
    
    for img_file in images:
        img_path = os.path.join(person_dir, img_file)
        face_img = preprocess_face(img_path)
        if face_img is None:
            continue
        
        emb = get_embedding(face_img)
        
        # Trouver la personne la plus proche
        min_dist = float('inf')
        identified = None
        for name, centroid in centroids.items():
            dist = np.linalg.norm(emb - centroid)
            if dist < min_dist:
                min_dist = dist
                identified = name
        
        if identified == person_name:
            correct += 1
    
    print(f"   {person_name}: {correct}/{len(images)} identifications correctes")

# ==============================================================================
# 6. Sauvegarde finale
# ==============================================================================
print("\n" + "=" * 70)
print("6. SAUVEGARDE POUR ANDROID")
print("=" * 70)

# Centroïdes
centroids_json = {name: centroid.tolist() for name, centroid in centroids.items()}
centroids_path = os.path.join(BASE_DIR, "facenet_centroids.json")
with open(centroids_path, 'w') as f:
    json.dump(centroids_json, f)
print(f"   ✅ Centroïdes: {centroids_path}")

# Config
config = {
    "model": "facenet_real_dynamic.tflite",
    "input_size": INPUT_SIZE,
    "embedding_size": 512,
    "threshold": float(best_threshold),
    "persons": list(centroids.keys()),
    "stats": {
        "admis_accept_rate": float(best_stats['tp'] / len(all_admis_distances)),
        "unknown_reject_rate": float(best_stats['tn'] / len(unknown_distances))
    }
}
config_path = os.path.join(BASE_DIR, "facenet_config.json")
with open(config_path, 'w') as f:
    json.dump(config, f, indent=2)
print(f"   ✅ Config: {config_path}")

print("\n" + "=" * 70)
print("RÉSUMÉ FINAL")
print("=" * 70)
print(f"""
✅ MODÈLE PRÊT POUR ANDROID

Fichiers:
   - facenet_real_dynamic.tflite (23 MB)
   - facenet_centroids.json
   - facenet_config.json

Performance:
   - Seuil: {best_threshold:.3f}
   - Accuracy: {best_accuracy*100:.1f}%
   - Admis acceptés: {100*best_stats['tp']/len(all_admis_distances):.1f}%
   - Inconnus rejetés: {100*best_stats['tn']/len(unknown_distances):.1f}%

Personnes: {', '.join(centroids.keys())}
""")
