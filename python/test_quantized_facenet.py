"""
Test approfondi des modèles FaceNet quantifiés
==============================================
Test avec tous les embeddings et les inconnus pour valider la discrimination
"""

import os
import json
import numpy as np
import cv2
import tensorflow as tf

print("=" * 70)
print("TEST APPROFONDI DES MODÈLES FACENET QUANTIFIÉS")
print("=" * 70)

# Configuration
BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")
ASSETS_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\FaceAccessApp\app\src\main\assets"

INPUT_SIZE = 160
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

# Tester le modèle Dynamic (le plus compact)
model_path = os.path.join(BASE_DIR, "facenet_dynamic.tflite")
print(f"\nTest du modèle: facenet_dynamic.tflite ({os.path.getsize(model_path)/1024/1024:.2f} MB)")

interpreter = tf.lite.Interpreter(model_path=model_path)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def get_embedding(face_img):
    input_data = np.expand_dims(face_img, axis=0).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    embedding = interpreter.get_tensor(output_details[0]['index'])[0]
    return embedding / np.linalg.norm(embedding)

# =============================================================================
# 1. GÉNÉRER TOUS LES EMBEDDINGS DES PERSONNES AUTORISÉES
# =============================================================================
print("\n" + "=" * 70)
print("1. GÉNÉRATION DES EMBEDDINGS (PERSONNES AUTORISÉES)")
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

# Calculer les centroïdes
centroids = {}
for person_name, embeddings in authorized_embeddings.items():
    centroid = np.mean(embeddings, axis=0)
    centroids[person_name] = centroid / np.linalg.norm(centroid)

# =============================================================================
# 2. TEST DES DISTANCES INTRA-PERSONNE
# =============================================================================
print("\n" + "=" * 70)
print("2. DISTANCES INTRA-PERSONNE (vers son propre centroïde)")
print("=" * 70)

all_admis_distances = []
for person_name, embeddings in authorized_embeddings.items():
    centroid = centroids[person_name]
    distances = [np.linalg.norm(emb - centroid) for emb in embeddings]
    all_admis_distances.extend(distances)
    print(f"   {person_name}: min={min(distances):.3f}, max={max(distances):.3f}, mean={np.mean(distances):.3f}")

print(f"\n   GLOBAL Admis: min={min(all_admis_distances):.3f}, max={max(all_admis_distances):.3f}, mean={np.mean(all_admis_distances):.3f}")

# =============================================================================
# 3. TEST DES DISTANCES INTER-PERSONNES
# =============================================================================
print("\n" + "=" * 70)
print("3. DISTANCES INTER-PERSONNES (entre centroïdes)")
print("=" * 70)

person_names = list(centroids.keys())
inter_distances = []
for i in range(len(person_names)):
    for j in range(i+1, len(person_names)):
        dist = np.linalg.norm(centroids[person_names[i]] - centroids[person_names[j]])
        inter_distances.append(dist)
        print(f"   {person_names[i]} <-> {person_names[j]}: {dist:.3f}")

print(f"\n   GLOBAL Inter: min={min(inter_distances):.3f}, max={max(inter_distances):.3f}, mean={np.mean(inter_distances):.3f}")

# =============================================================================
# 4. TEST AVEC LES INCONNUS
# =============================================================================
print("\n" + "=" * 70)
print("4. DISTANCES DES INCONNUS (NonAdmis)")
print("=" * 70)

unknown_distances = []
unknown_results = []

count = 0
for img_file in os.listdir(NON_ADMIS_DIR):
    if count >= 50:  # Limiter pour le test
        break
    if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        continue
    
    img_path = os.path.join(NON_ADMIS_DIR, img_file)
    face_img = preprocess_face(img_path)
    if face_img is None:
        continue
    
    emb = get_embedding(face_img)
    
    # Trouver la distance minimale avec les centroïdes
    min_dist = float('inf')
    closest = None
    for person_name, centroid in centroids.items():
        dist = np.linalg.norm(emb - centroid)
        if dist < min_dist:
            min_dist = dist
            closest = person_name
    
    unknown_distances.append(min_dist)
    unknown_results.append((img_file, min_dist, closest))
    count += 1

# Afficher quelques exemples
print("   Exemples (10 premiers):")
for name, dist, closest in unknown_results[:10]:
    print(f"      {name}: dist={dist:.3f} -> {closest}")

print(f"\n   GLOBAL Inconnus: min={min(unknown_distances):.3f}, max={max(unknown_distances):.3f}, mean={np.mean(unknown_distances):.3f}")

# =============================================================================
# 5. ANALYSE DE LA DISCRIMINATION
# =============================================================================
print("\n" + "=" * 70)
print("5. ANALYSE DE LA DISCRIMINATION")
print("=" * 70)

max_admis = max(all_admis_distances)
min_inconnu = min(unknown_distances)

print(f"\n   Max distance Admis (vers centroïde): {max_admis:.3f}")
print(f"   Min distance Inconnus: {min_inconnu:.3f}")

if max_admis < min_inconnu:
    gap = min_inconnu - max_admis
    optimal_threshold = max_admis + gap/2
    print(f"\n   ✅ EXCELLENTE DISCRIMINATION!")
    print(f"   Gap: {gap:.3f}")
    print(f"   Seuil optimal: {optimal_threshold:.3f}")
else:
    # Calculer le chevauchement
    overlap_admis = sum(1 for d in all_admis_distances if d > min_inconnu)
    overlap_inconnu = sum(1 for d in unknown_distances if d < max_admis)
    
    print(f"\n   ⚠️ CHEVAUCHEMENT DÉTECTÉ")
    print(f"   Admis au-dessus de min_inconnu: {overlap_admis}/{len(all_admis_distances)} ({100*overlap_admis/len(all_admis_distances):.1f}%)")
    print(f"   Inconnus en-dessous de max_admis: {overlap_inconnu}/{len(unknown_distances)} ({100*overlap_inconnu/len(unknown_distances):.1f}%)")
    
    # Trouver le meilleur seuil
    best_threshold = 0
    best_accuracy = 0
    
    for threshold in np.arange(0.3, 1.5, 0.01):
        admis_correct = sum(1 for d in all_admis_distances if d < threshold)
        inconnu_correct = sum(1 for d in unknown_distances if d >= threshold)
        accuracy = (admis_correct + inconnu_correct) / (len(all_admis_distances) + len(unknown_distances))
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold
    
    print(f"\n   Meilleur seuil trouvé: {best_threshold:.3f}")
    print(f"   Accuracy avec ce seuil: {best_accuracy*100:.1f}%")
    
    # Détails avec ce seuil
    admis_accept = sum(1 for d in all_admis_distances if d < best_threshold)
    inconnu_reject = sum(1 for d in unknown_distances if d >= best_threshold)
    
    print(f"\n   Avec seuil = {best_threshold:.3f}:")
    print(f"   - Admis correctement acceptés: {admis_accept}/{len(all_admis_distances)} ({100*admis_accept/len(all_admis_distances):.1f}%)")
    print(f"   - Inconnus correctement rejetés: {inconnu_reject}/{len(unknown_distances)} ({100*inconnu_reject/len(unknown_distances):.1f}%)")
    
    optimal_threshold = best_threshold

# =============================================================================
# 6. SAUVEGARDER LES EMBEDDINGS ET LA CONFIG
# =============================================================================
print("\n" + "=" * 70)
print("6. SAUVEGARDE POUR ANDROID")
print("=" * 70)

# Sauvegarder les centroïdes
centroids_json = {name: centroid.tolist() for name, centroid in centroids.items()}
centroids_path = os.path.join(BASE_DIR, "facenet_centroids_quantized.json")
with open(centroids_path, 'w') as f:
    json.dump(centroids_json, f)
print(f"   ✅ Centroïdes: {centroids_path} ({os.path.getsize(centroids_path)/1024:.2f} KB)")

# Config
config = {
    "input_size": INPUT_SIZE,
    "embedding_size": 512,
    "threshold": float(optimal_threshold),
    "persons": list(centroids.keys())
}
config_path = os.path.join(BASE_DIR, "facenet_config_quantized.json")
with open(config_path, 'w') as f:
    json.dump(config, f, indent=2)
print(f"   ✅ Config: {config_path}")

print("\n" + "=" * 70)
print("RÉSUMÉ")
print("=" * 70)
print(f"""
Modèle: facenet_dynamic.tflite (23 MB)
Seuil recommandé: {optimal_threshold:.3f}
Personnes: {', '.join(centroids.keys())}
""")
