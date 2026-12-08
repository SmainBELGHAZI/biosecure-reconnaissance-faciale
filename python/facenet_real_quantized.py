"""
FaceNet Réel avec Quantification Optimisée
==========================================
Utilise le vrai modèle keras-facenet (InceptionResNetV1) pré-entraîné sur VGGFace2
et applique la quantification pour réduire la taille.
"""

import os
import json
import numpy as np
import cv2

# ==============================================================================
# CONFIGURATION
# ==============================================================================
BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")
INPUT_SIZE = 160
EMBEDDING_SIZE = 512

print("=" * 70)
print("FACENET RÉEL AVEC QUANTIFICATION")
print("=" * 70)

# ==============================================================================
# CHARGER LE VRAI FACENET
# ==============================================================================
print("\n1. Chargement du vrai FaceNet (keras-facenet)...")

from keras_facenet import FaceNet

# Le modèle sera téléchargé automatiquement si pas présent
embedder = FaceNet()
print(f"   ✅ Modèle chargé: InceptionResNetV1")
print(f"   Taille embedding: {EMBEDDING_SIZE}")

# ==============================================================================
# DÉTECTEUR DE VISAGE
# ==============================================================================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def preprocess_face(image_path):
    """Préprocesse une image pour FaceNet"""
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
    """Obtient l'embedding FaceNet pour un visage"""
    # keras-facenet attend [N, H, W, C]
    embedding = embedder.embeddings(np.expand_dims(face_img, axis=0))[0]
    return embedding / np.linalg.norm(embedding)

# ==============================================================================
# GÉNÉRER LES EMBEDDINGS DES PERSONNES AUTORISÉES
# ==============================================================================
print("\n2. Génération des embeddings des personnes autorisées...")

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

# ==============================================================================
# CALCULER LES CENTROÏDES
# ==============================================================================
print("\n3. Calcul des centroïdes...")

centroids = {}
for person_name, embeddings in authorized_embeddings.items():
    centroid = np.mean(embeddings, axis=0)
    centroids[person_name] = centroid / np.linalg.norm(centroid)

# ==============================================================================
# TEST DISTANCES INTRA-PERSONNE
# ==============================================================================
print("\n4. Distances intra-personne (vers son propre centroïde)...")

all_admis_distances = []
for person_name, embeddings in authorized_embeddings.items():
    centroid = centroids[person_name]
    distances = [np.linalg.norm(emb - centroid) for emb in embeddings]
    all_admis_distances.extend(distances)
    print(f"   {person_name}: min={min(distances):.4f}, max={max(distances):.4f}, mean={np.mean(distances):.4f}")

print(f"\n   GLOBAL Admis: min={min(all_admis_distances):.4f}, max={max(all_admis_distances):.4f}")

# ==============================================================================
# TEST AVEC LES INCONNUS
# ==============================================================================
print("\n5. Test avec les inconnus (NonAdmis)...")

unknown_distances = []
count = 0
for img_file in os.listdir(NON_ADMIS_DIR):
    if count >= 100:  # Tester 100 inconnus
        break
    if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        continue
    
    img_path = os.path.join(NON_ADMIS_DIR, img_file)
    face_img = preprocess_face(img_path)
    if face_img is None:
        continue
    
    emb = get_embedding(face_img)
    
    # Trouver la distance minimale
    min_dist = min(np.linalg.norm(emb - centroid) for centroid in centroids.values())
    unknown_distances.append(min_dist)
    count += 1

print(f"   Inconnus testés: {len(unknown_distances)}")
print(f"   GLOBAL Inconnus: min={min(unknown_distances):.4f}, max={max(unknown_distances):.4f}")

# ==============================================================================
# ANALYSE DISCRIMINATION
# ==============================================================================
print("\n6. Analyse de la discrimination...")

max_admis = max(all_admis_distances)
min_inconnu = min(unknown_distances)

print(f"\n   Max distance Admis: {max_admis:.4f}")
print(f"   Min distance Inconnus: {min_inconnu:.4f}")

if max_admis < min_inconnu:
    gap = min_inconnu - max_admis
    optimal_threshold = max_admis + gap/2
    print(f"\n   ✅ EXCELLENTE DISCRIMINATION!")
    print(f"   Gap: {gap:.4f}")
    print(f"   Seuil optimal: {optimal_threshold:.4f}")
else:
    # Trouver le meilleur seuil
    best_threshold = 0
    best_f1 = 0
    best_stats = {}
    
    for threshold in np.arange(0.3, 1.5, 0.01):
        tp = sum(1 for d in all_admis_distances if d < threshold)  # Admis correctement acceptés
        fn = sum(1 for d in all_admis_distances if d >= threshold)  # Admis incorrectement rejetés
        tn = sum(1 for d in unknown_distances if d >= threshold)  # Inconnus correctement rejetés
        fp = sum(1 for d in unknown_distances if d < threshold)  # Inconnus incorrectement acceptés
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
            best_stats = {'tp': tp, 'fn': fn, 'tn': tn, 'fp': fp, 'precision': precision, 'recall': recall}
    
    optimal_threshold = best_threshold
    print(f"\n   Meilleur seuil: {optimal_threshold:.4f}")
    print(f"   F1 Score: {best_f1:.4f}")
    print(f"   - Admis acceptés: {best_stats['tp']}/{len(all_admis_distances)} ({100*best_stats['tp']/len(all_admis_distances):.1f}%)")
    print(f"   - Inconnus rejetés: {best_stats['tn']}/{len(unknown_distances)} ({100*best_stats['tn']/len(unknown_distances):.1f}%)")

# ==============================================================================
# CONVERSION EN TFLITE AVEC QUANTIFICATION
# ==============================================================================
print("\n7. Conversion en TFLite avec quantification...")

import tensorflow as tf

# Récupérer le modèle Keras sous-jacent
keras_model = embedder.model

# Créer un modèle avec input shape fixe
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model

# Utiliser le modèle directement
input_tensor = Input(shape=(160, 160, 3), dtype=tf.float32, name='input')
# Le modèle keras-facenet attend des images normalisées
output = keras_model(input_tensor)
fixed_model = Model(inputs=input_tensor, outputs=output, name='facenet_fixed')

# Sauvegarder en SavedModel
saved_model_dir = os.path.join(BASE_DIR, "facenet_real_savedmodel")
fixed_model.save(saved_model_dir, save_format='tf')
print(f"   SavedModel sauvegardé")

# Convertir en TFLite avec quantification dynamique
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]

tflite_model = converter.convert()

# Sauvegarder
tflite_path = os.path.join(BASE_DIR, "facenet_real_fp16.tflite")
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

print(f"   ✅ TFLite: {tflite_path} ({os.path.getsize(tflite_path)/1024/1024:.2f} MB)")

# ==============================================================================
# VÉRIFICATION DU MODÈLE TFLITE
# ==============================================================================
print("\n8. Vérification du modèle TFLite...")

interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"   Input: {input_details[0]['shape']}, {input_details[0]['dtype']}")
print(f"   Output: {output_details[0]['shape']}")

# Test rapide
test_img = preprocess_face(os.path.join(ADMIS_DIR, "Smain", os.listdir(os.path.join(ADMIS_DIR, "Smain"))[0]))
input_data = np.expand_dims(test_img, axis=0).astype(np.float32)
interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()
test_emb = interpreter.get_tensor(output_details[0]['index'])[0]
print(f"   Test embedding dim: {len(test_emb)}")

# ==============================================================================
# SAUVEGARDER LA CONFIGURATION
# ==============================================================================
print("\n9. Sauvegarde de la configuration...")

# Centroïdes
centroids_json = {name: centroid.tolist() for name, centroid in centroids.items()}
centroids_path = os.path.join(BASE_DIR, "facenet_real_centroids.json")
with open(centroids_path, 'w') as f:
    json.dump(centroids_json, f)
print(f"   ✅ Centroïdes: {centroids_path}")

# Config
config = {
    "input_size": INPUT_SIZE,
    "embedding_size": EMBEDDING_SIZE,
    "threshold": float(optimal_threshold),
    "persons": list(centroids.keys())
}
config_path = os.path.join(BASE_DIR, "facenet_real_config.json")
with open(config_path, 'w') as f:
    json.dump(config, f, indent=2)
print(f"   ✅ Config: {config_path}")

print("\n" + "=" * 70)
print("RÉSUMÉ")
print("=" * 70)
print(f"""
Modèle: facenet_real_fp16.tflite ({os.path.getsize(tflite_path)/1024/1024:.2f} MB)
Seuil: {optimal_threshold:.4f}
Personnes: {', '.join(centroids.keys())}

Max distance Admis: {max_admis:.4f}
Min distance Inconnus: {min_inconnu:.4f}
""")
