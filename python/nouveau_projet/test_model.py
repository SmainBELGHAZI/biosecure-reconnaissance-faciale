"""
Test du modèle TFLite généré
============================
Vérifie que le modèle fonctionne correctement avant déploiement
"""

import os
import numpy as np
import cv2
import tensorflow as tf

print("=" * 70)
print("TEST DU MODÈLE TFLITE")
print("=" * 70)

# Configuration
BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
MODEL_PATH = os.path.join(BASE_DIR, "nouveau_projet", "face_classifier.tflite")
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")
IMG_SIZE = 224

print(f"\nModèle: {MODEL_PATH}")
print(f"Taille: {os.path.getsize(MODEL_PATH)/1024/1024:.2f} MB")

# Charger le modèle
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"Input: {input_details[0]['shape']}")
print(f"Output: {output_details[0]['shape']}")

# Détecteur de visages
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def predict(image_path):
    """Prédit si une image est Admis ou NonAdmis"""
    img = cv2.imread(image_path)
    if img is None:
        return None, None
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        margin = int(0.2 * max(w, h))
        x1, y1 = max(0, x - margin), max(0, y - margin)
        x2, y2 = min(img_rgb.shape[1], x + w + margin), min(img_rgb.shape[0], y + h + margin)
        face_img = img_rgb[y1:y2, x1:x2]
    else:
        face_img = img_rgb
    
    face_img = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
    face_img = face_img.astype(np.float32) / 255.0
    
    input_data = np.expand_dims(face_img, axis=0)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0][0]
    
    return output, "ADMIS" if output < 0.5 else "NON ADMIS"

# Test sur les personnes ADMISES
print("\n" + "=" * 70)
print("TEST SUR LES PERSONNES ADMISES")
print("=" * 70)

admis_results = []
for person_name in sorted(os.listdir(ADMIS_DIR)):
    person_dir = os.path.join(ADMIS_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue
    
    images = [f for f in os.listdir(person_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:10]
    correct = 0
    outputs = []
    
    for img_file in images:
        img_path = os.path.join(person_dir, img_file)
        output, label = predict(img_path)
        if output is not None:
            outputs.append(output)
            if label == "ADMIS":
                correct += 1
    
    if outputs:
        print(f"\n   {person_name}:")
        print(f"      Correct: {correct}/{len(outputs)}")
        print(f"      Output: min={min(outputs):.4f}, max={max(outputs):.4f}, mean={np.mean(outputs):.4f}")
        admis_results.extend(outputs)

# Test sur les personnes NON ADMISES
print("\n" + "=" * 70)
print("TEST SUR LES PERSONNES NON ADMISES")
print("=" * 70)

non_admis_results = []
count = 0
correct = 0

for img_file in os.listdir(NON_ADMIS_DIR)[:50]:
    if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue
    
    img_path = os.path.join(NON_ADMIS_DIR, img_file)
    output, label = predict(img_path)
    
    if output is not None:
        non_admis_results.append(output)
        if label == "NON ADMIS":
            correct += 1
        count += 1

print(f"\n   Testés: {count}")
print(f"   Correct: {correct}/{count}")
print(f"   Output: min={min(non_admis_results):.4f}, max={max(non_admis_results):.4f}, mean={np.mean(non_admis_results):.4f}")

# Résumé
print("\n" + "=" * 70)
print("RÉSUMÉ")
print("=" * 70)

print(f"\n   Admis - Output range: [{min(admis_results):.4f}, {max(admis_results):.4f}]")
print(f"   NonAdmis - Output range: [{min(non_admis_results):.4f}, {max(non_admis_results):.4f}]")

if max(admis_results) < min(non_admis_results):
    gap = min(non_admis_results) - max(admis_results)
    print(f"\n   ✅ EXCELLENTE SÉPARATION! Gap = {gap:.4f}")
    print(f"   Seuil recommandé: {(max(admis_results) + min(non_admis_results))/2:.4f}")
elif max(admis_results) < 0.5 and min(non_admis_results) > 0.5:
    print(f"\n   ✅ BONNE SÉPARATION avec seuil 0.5")
else:
    print(f"\n   ⚠️ Chevauchement possible, ajuster le seuil")
