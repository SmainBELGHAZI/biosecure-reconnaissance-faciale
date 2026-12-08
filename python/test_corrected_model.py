"""
Test du modèle corrigé - Simulation Android
============================================
"""

import os
import numpy as np
import cv2
import tensorflow as tf

print("=" * 70)
print("TEST DU MODÈLE CORRIGÉ")
print("=" * 70)

ASSETS_PATH = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\FaceAccessApp\app\src\main\assets"
MODEL_PATH = os.path.join(ASSETS_PATH, "face_classifier.tflite")
BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")

INPUT_SIZE = 160
ADMIS_THRESHOLD = 0.5  # Nouveau seuil

print(f"\nModèle: {MODEL_PATH}")
print(f"Taille: {os.path.getsize(MODEL_PATH)/1024/1024:.2f} MB")
print(f"Seuil: {ADMIS_THRESHOLD}")

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        margin = int(0.1 * max(w, h))
        x1, y1 = max(0, x - margin), max(0, y - margin)
        x2, y2 = min(img_rgb.shape[1], x + w + margin), min(img_rgb.shape[0], y + h + margin)
        face_img = img_rgb[y1:y2, x1:x2]
    else:
        face_img = img_rgb
    
    face_img = cv2.resize(face_img, (INPUT_SIZE, INPUT_SIZE))
    face_img = face_img.astype(np.float32) / 255.0
    return face_img

def classify(face_img):
    input_data = np.expand_dims(face_img, axis=0).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0][0]
    
    is_admis = output < ADMIS_THRESHOLD
    label = "Admis" if is_admis else "NonAdmis"
    
    return label, output

# Test Admis
print("\n" + "=" * 70)
print("TEST PERSONNES AUTORISÉES (ADMIS)")
print("=" * 70)

total_admis = 0
correct_admis = 0
for person in sorted(os.listdir(ADMIS_DIR)):
    person_dir = os.path.join(ADMIS_DIR, person)
    if not os.path.isdir(person_dir):
        continue
    
    images = [f for f in os.listdir(person_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:15]
    
    correct = 0
    outputs = []
    for img in images:
        face = preprocess_image(os.path.join(person_dir, img))
        if face is None:
            continue
        label, output = classify(face)
        outputs.append(output)
        if label == "Admis":
            correct += 1
    
    total_admis += len(outputs)
    correct_admis += correct
    
    status = "✅" if correct == len(outputs) else f"⚠️ {len(outputs)-correct} erreurs"
    print(f"   {person}: {correct}/{len(outputs)} Admis | outputs: [{min(outputs):.2f}, {max(outputs):.2f}] {status}")

# Test NonAdmis
print("\n" + "=" * 70)
print("TEST INCONNUS (NON ADMIS)")
print("=" * 70)

total_nonadmis = 0
correct_nonadmis = 0
for img in os.listdir(NON_ADMIS_DIR)[:30]:
    if not img.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue
    
    face = preprocess_image(os.path.join(NON_ADMIS_DIR, img))
    if face is None:
        continue
    
    label, output = classify(face)
    total_nonadmis += 1
    if label == "NonAdmis":
        correct_nonadmis += 1

print(f"   {correct_nonadmis}/{total_nonadmis} correctement rejetés")

# Résumé
print("\n" + "=" * 70)
print("RÉSUMÉ")
print("=" * 70)
print(f"""
   Admis correctement acceptés: {correct_admis}/{total_admis} ({100*correct_admis/total_admis:.1f}%)
   Inconnus correctement rejetés: {correct_nonadmis}/{total_nonadmis} ({100*correct_nonadmis/total_nonadmis:.1f}%)
   
   Accuracy globale: {100*(correct_admis + correct_nonadmis)/(total_admis + total_nonadmis):.1f}%
""")

if correct_admis/total_admis > 0.9 and correct_nonadmis/total_nonadmis > 0.8:
    print("   ✅ LE MODÈLE EST PRÊT POUR L'APPLICATION!")
else:
    print("   ⚠️ Le modèle a besoin d'ajustements")
