"""
Comparaison FP16 vs Dynamic - Quel modèle utiliser ?
====================================================
"""

import os
import numpy as np
import cv2
import tensorflow as tf

print("=" * 70)
print("COMPARAISON DES MODÈLES TFLITE")
print("=" * 70)

BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")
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

# Charger quelques images de test
print("\n1. Chargement des images de test...")

test_admis = []
for person in ["Smain", "Flo"]:
    person_dir = os.path.join(ADMIS_DIR, person)
    images = [f for f in os.listdir(person_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:3]
    for img in images:
        face = preprocess_face(os.path.join(person_dir, img))
        if face is not None:
            test_admis.append((person, face))

test_inconnu = []
for img in os.listdir(NON_ADMIS_DIR)[:6]:
    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
        face = preprocess_face(os.path.join(NON_ADMIS_DIR, img))
        if face is not None:
            test_inconnu.append((img, face))

print(f"   Admis: {len(test_admis)}, Inconnus: {len(test_inconnu)}")

# Tester chaque modèle
models_to_test = [
    ("facenet_real_fp16.tflite", "FP16 (vrai FaceNet)"),
    ("facenet_real_dynamic.tflite", "Dynamic"),
]

for model_file, model_name in models_to_test:
    model_path = os.path.join(BASE_DIR, model_file)
    if not os.path.exists(model_path):
        print(f"\n❌ {model_name}: fichier non trouvé")
        continue
    
    print(f"\n{'='*70}")
    print(f"TEST: {model_name}")
    print(f"Taille: {os.path.getsize(model_path)/1024/1024:.2f} MB")
    print(f"{'='*70}")
    
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    def get_embedding(face_img):
        input_data = np.expand_dims(face_img, axis=0).astype(np.float32)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        emb = interpreter.get_tensor(output_details[0]['index'])[0]
        return emb / np.linalg.norm(emb)
    
    # Calculer les embeddings
    admis_embeddings = {}
    for person, face in test_admis:
        if person not in admis_embeddings:
            admis_embeddings[person] = []
        admis_embeddings[person].append(get_embedding(face))
    
    # Centroïdes
    centroids = {}
    for person, embs in admis_embeddings.items():
        c = np.mean(embs, axis=0)
        centroids[person] = c / np.linalg.norm(c)
    
    # Test Admis
    print("\nDistances Admis (vers leur centroïde):")
    for person, face in test_admis:
        emb = get_embedding(face)
        dist = np.linalg.norm(emb - centroids[person])
        print(f"   {person}: {dist:.4f}")
    
    # Test Inconnus
    print("\nDistances Inconnus (vers le centroïde le plus proche):")
    for name, face in test_inconnu:
        emb = get_embedding(face)
        min_dist = min(np.linalg.norm(emb - c) for c in centroids.values())
        closest = min(centroids.keys(), key=lambda p: np.linalg.norm(emb - centroids[p]))
        print(f"   {name}: {min_dist:.4f} (proche de {closest})")
    
    # Discrimination
    admis_dists = [np.linalg.norm(get_embedding(face) - centroids[person]) for person, face in test_admis]
    inconnu_dists = [min(np.linalg.norm(get_embedding(face) - c) for c in centroids.values()) for _, face in test_inconnu]
    
    print(f"\n   Max Admis: {max(admis_dists):.4f}")
    print(f"   Min Inconnus: {min(inconnu_dists):.4f}")
    
    if max(admis_dists) < min(inconnu_dists):
        print(f"   ✅ BONNE DISCRIMINATION (gap = {min(inconnu_dists) - max(admis_dists):.4f})")
    else:
        print(f"   ⚠️ CHEVAUCHEMENT")

print("\n" + "=" * 70)
print("CONCLUSION")
print("=" * 70)
