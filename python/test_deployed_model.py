"""
Test du modèle face_classifier.tflite déployé
=============================================
Reproduit exactement ce que fait l'application Android
"""

import os
import numpy as np
import cv2
import tensorflow as tf

print("=" * 70)
print("TEST DU MODÈLE DÉPLOYÉ - SIMULATION ANDROID")
print("=" * 70)

# Chemins
ASSETS_PATH = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\FaceAccessApp\app\src\main\assets"
MODEL_PATH = os.path.join(ASSETS_PATH, "face_classifier.tflite")
BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")

INPUT_SIZE = 160
ADMIS_THRESHOLD = 0.3  # Même seuil que dans l'app Android

print(f"\nModèle: {MODEL_PATH}")
print(f"Taille: {os.path.getsize(MODEL_PATH)/1024/1024:.2f} MB")

# Charger le modèle
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"\nInput shape: {input_details[0]['shape']}")
print(f"Input dtype: {input_details[0]['dtype']}")
print(f"Output shape: {output_details[0]['shape']}")
print(f"Output dtype: {output_details[0]['dtype']}")

# Détecteur de visages (même que sur Android avec CameraX)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def preprocess_image_android_style(image_path):
    """
    Prétraitement identique à l'application Android:
    - Redimensionner à 160x160
    - Normaliser en [0, 1] (RGB / 255.0)
    """
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # Convertir en RGB (Android utilise RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Détecter le visage
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        # Petite marge
        margin = int(0.1 * max(w, h))
        x1, y1 = max(0, x - margin), max(0, y - margin)
        x2, y2 = min(img_rgb.shape[1], x + w + margin), min(img_rgb.shape[0], y + h + margin)
        face_img = img_rgb[y1:y2, x1:x2]
    else:
        face_img = img_rgb
    
    # Redimensionner à 160x160 (comme Android Bitmap.createScaledBitmap)
    face_img = cv2.resize(face_img, (INPUT_SIZE, INPUT_SIZE))
    
    # Normaliser en [0, 1] (comme l'app Android: / 255.0f)
    face_img = face_img.astype(np.float32) / 255.0
    
    return face_img

def classify(face_img):
    """Classification identique à Android"""
    input_data = np.expand_dims(face_img, axis=0).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0][0]
    
    is_admis = output < ADMIS_THRESHOLD
    label = "Admis" if is_admis else "NonAdmis"
    
    return label, output

# =============================================================================
# TEST 1: Images des personnes autorisées
# =============================================================================
print("\n" + "=" * 70)
print("TEST PERSONNES AUTORISÉES (ADMIS)")
print("=" * 70)

admis_results = []
for person in sorted(os.listdir(ADMIS_DIR)):
    person_dir = os.path.join(ADMIS_DIR, person)
    if not os.path.isdir(person_dir):
        continue
    
    images = [f for f in os.listdir(person_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:10]
    
    correct = 0
    outputs = []
    for img in images:
        face = preprocess_image_android_style(os.path.join(person_dir, img))
        if face is None:
            continue
        label, output = classify(face)
        outputs.append(output)
        if label == "Admis":
            correct += 1
    
    admis_results.extend(outputs)
    print(f"   {person}: {correct}/{len(images)} classés Admis | outputs: min={min(outputs):.4f}, max={max(outputs):.4f}")

# =============================================================================
# TEST 2: Images des inconnus (NonAdmis)
# =============================================================================
print("\n" + "=" * 70)
print("TEST INCONNUS (NON ADMIS)")
print("=" * 70)

nonadmis_results = []
count = 0
for img in os.listdir(NON_ADMIS_DIR)[:30]:
    if not img.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue
    
    face = preprocess_image_android_style(os.path.join(NON_ADMIS_DIR, img))
    if face is None:
        continue
    
    label, output = classify(face)
    nonadmis_results.append((img, label, output))
    count += 1

# Afficher les résultats
correct_reject = sum(1 for _, label, _ in nonadmis_results if label == "NonAdmis")
print(f"   {correct_reject}/{len(nonadmis_results)} correctement rejetés")
print("\n   Exemples:")
for name, label, output in nonadmis_results[:10]:
    status = "✅" if label == "NonAdmis" else "❌ FAUX POSITIF"
    print(f"      {name}: {label} (output={output:.4f}) {status}")

# =============================================================================
# ANALYSE
# =============================================================================
print("\n" + "=" * 70)
print("ANALYSE")
print("=" * 70)

nonadmis_outputs = [o for _, _, o in nonadmis_results]
print(f"\n   Seuil actuel: {ADMIS_THRESHOLD}")
print(f"\n   Outputs Admis: min={min(admis_results):.4f}, max={max(admis_results):.4f}")
print(f"   Outputs NonAdmis: min={min(nonadmis_outputs):.4f}, max={max(nonadmis_outputs):.4f}")

# Calculer le meilleur seuil
best_threshold = 0
best_accuracy = 0
for t in np.arange(0.0, 1.0, 0.01):
    admis_correct = sum(1 for o in admis_results if o < t)
    nonadmis_correct = sum(1 for o in nonadmis_outputs if o >= t)
    acc = (admis_correct + nonadmis_correct) / (len(admis_results) + len(nonadmis_outputs))
    if acc > best_accuracy:
        best_accuracy = acc
        best_threshold = t

print(f"\n   Meilleur seuil: {best_threshold:.2f}")
print(f"   Meilleure accuracy: {best_accuracy*100:.1f}%")

# Avec le meilleur seuil
admis_ok = sum(1 for o in admis_results if o < best_threshold)
nonadmis_ok = sum(1 for o in nonadmis_outputs if o >= best_threshold)
print(f"\n   Avec seuil={best_threshold:.2f}:")
print(f"   - Admis acceptés: {admis_ok}/{len(admis_results)} ({100*admis_ok/len(admis_results):.1f}%)")
print(f"   - NonAdmis rejetés: {nonadmis_ok}/{len(nonadmis_outputs)} ({100*nonadmis_ok/len(nonadmis_outputs):.1f}%)")
