"""
Trouver le seuil optimal
========================
"""

import os
import numpy as np
import cv2
import tensorflow as tf

print("=" * 70)
print("RECHERCHE DU SEUIL OPTIMAL")
print("=" * 70)

ASSETS_PATH = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\FaceAccessApp\app\src\main\assets"
MODEL_PATH = os.path.join(ASSETS_PATH, "face_classifier.tflite")
BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")
INPUT_SIZE = 160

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

def get_output(face_img):
    input_data = np.expand_dims(face_img, axis=0).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    return interpreter.get_tensor(output_details[0]['index'])[0][0]

# Collecter TOUS les outputs
print("\nCollecte des outputs sur TOUTES les images...")

admis_outputs = []
for person in os.listdir(ADMIS_DIR):
    person_dir = os.path.join(ADMIS_DIR, person)
    if not os.path.isdir(person_dir):
        continue
    for img in os.listdir(person_dir):
        if img.lower().endswith(('.jpg', '.jpeg', '.png')):
            face = preprocess_image(os.path.join(person_dir, img))
            if face is not None:
                admis_outputs.append(get_output(face))

nonadmis_outputs = []
for img in os.listdir(NON_ADMIS_DIR)[:200]:  # 200 inconnus
    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
        face = preprocess_image(os.path.join(NON_ADMIS_DIR, img))
        if face is not None:
            nonadmis_outputs.append(get_output(face))

print(f"   Admis: {len(admis_outputs)} images")
print(f"   NonAdmis: {len(nonadmis_outputs)} images")

# Statistiques
print("\n" + "=" * 70)
print("STATISTIQUES DES OUTPUTS")
print("=" * 70)
print(f"\n   Admis: min={min(admis_outputs):.3f}, max={max(admis_outputs):.3f}, mean={np.mean(admis_outputs):.3f}")
print(f"   NonAdmis: min={min(nonadmis_outputs):.3f}, max={max(nonadmis_outputs):.3f}, mean={np.mean(nonadmis_outputs):.3f}")

# Recherche du meilleur seuil
print("\n" + "=" * 70)
print("RECHERCHE DU SEUIL OPTIMAL")
print("=" * 70)

best_threshold = 0
best_score = 0
best_stats = {}

for threshold in np.arange(-2.0, 3.0, 0.1):
    admis_correct = sum(1 for o in admis_outputs if o < threshold)
    nonadmis_correct = sum(1 for o in nonadmis_outputs if o >= threshold)
    
    # Privilégier les Admis (TPR) tout en gardant une bonne rejection
    tpr = admis_correct / len(admis_outputs)  # True Positive Rate
    tnr = nonadmis_correct / len(nonadmis_outputs)  # True Negative Rate
    
    # Score équilibré avec bonus pour les Admis
    score = 0.6 * tpr + 0.4 * tnr
    
    if score > best_score:
        best_score = score
        best_threshold = threshold
        best_stats = {
            'tpr': tpr, 'tnr': tnr,
            'admis_ok': admis_correct, 'nonadmis_ok': nonadmis_correct
        }

print(f"\n   Meilleur seuil: {best_threshold:.1f}")
print(f"\n   Avec ce seuil:")
print(f"   - Admis acceptés: {best_stats['admis_ok']}/{len(admis_outputs)} ({100*best_stats['tpr']:.1f}%)")
print(f"   - NonAdmis rejetés: {best_stats['nonadmis_ok']}/{len(nonadmis_outputs)} ({100*best_stats['tnr']:.1f}%)")

# Tester quelques seuils courants
print("\n" + "=" * 70)
print("COMPARAISON DES SEUILS")
print("=" * 70)

for t in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
    admis_ok = sum(1 for o in admis_outputs if o < t)
    nonadmis_ok = sum(1 for o in nonadmis_outputs if o >= t)
    tpr = 100 * admis_ok / len(admis_outputs)
    tnr = 100 * nonadmis_ok / len(nonadmis_outputs)
    print(f"   Seuil {t:.1f}: Admis={tpr:.0f}%, NonAdmis rejetés={tnr:.0f}%")

print(f"\n   ➡️ SEUIL RECOMMANDÉ: {best_threshold:.1f}")
