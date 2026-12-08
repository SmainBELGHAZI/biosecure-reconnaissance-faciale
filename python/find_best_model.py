"""
Test de tous les modèles TFLite pour trouver le bon
====================================================
"""

import os
import numpy as np
import cv2
import tensorflow as tf

print("=" * 70)
print("TEST DE TOUS LES MODÈLES BINAIRES")
print("=" * 70)

BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")
INPUT_SIZE = 160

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

# Charger des images de test
print("\nChargement des images de test...")
admis_images = []
for person in ["Smain", "Flo", "JC", "Yassine"]:
    person_dir = os.path.join(ADMIS_DIR, person)
    if os.path.isdir(person_dir):
        for img in os.listdir(person_dir)[:5]:
            if img.lower().endswith(('.jpg', '.jpeg', '.png')):
                face = preprocess_image(os.path.join(person_dir, img))
                if face is not None:
                    admis_images.append((person, face))

nonadmis_images = []
for img in os.listdir(NON_ADMIS_DIR)[:10]:
    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
        face = preprocess_image(os.path.join(NON_ADMIS_DIR, img))
        if face is not None:
            nonadmis_images.append((img, face))

print(f"   Admis: {len(admis_images)}, NonAdmis: {len(nonadmis_images)}")

# Liste des modèles candidats (ceux qui semblent être des classificateurs binaires)
models_to_test = [
    "face_classifier_android_compatible.tflite",
    "face_classifier_android.tflite",
    "face_classifier_trained.tflite",
    "face_classifier_clean.tflite",
    "face_classifier.tflite",
    "admis_classifier_compatible.tflite",
    "admis_classifier_improved.tflite",
]

results = {}

for model_name in models_to_test:
    model_path = os.path.join(BASE_DIR, model_name)
    if not os.path.exists(model_path):
        continue
    
    print(f"\n{'='*70}")
    print(f"TEST: {model_name} ({os.path.getsize(model_path)/1024/1024:.2f} MB)")
    print("="*70)
    
    try:
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print(f"   Input: {input_details[0]['shape']}")
        print(f"   Output: {output_details[0]['shape']}")
        
        # Test sur les Admis
        admis_outputs = []
        for person, face in admis_images:
            input_data = np.expand_dims(face, axis=0).astype(np.float32)
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            out = interpreter.get_tensor(output_details[0]['index'])
            
            # Gérer différents formats de sortie
            if out.shape[-1] == 1:
                val = out[0][0]
            elif out.shape[-1] == 2:
                val = out[0][1]  # Probabilité classe NonAdmis
            else:
                val = out[0][0]
            
            admis_outputs.append(val)
        
        # Test sur les NonAdmis
        nonadmis_outputs = []
        for name, face in nonadmis_images:
            input_data = np.expand_dims(face, axis=0).astype(np.float32)
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            out = interpreter.get_tensor(output_details[0]['index'])
            
            if out.shape[-1] == 1:
                val = out[0][0]
            elif out.shape[-1] == 2:
                val = out[0][1]
            else:
                val = out[0][0]
            
            nonadmis_outputs.append(val)
        
        # Analyse
        print(f"\n   Outputs Admis: min={min(admis_outputs):.4f}, max={max(admis_outputs):.4f}, mean={np.mean(admis_outputs):.4f}")
        print(f"   Outputs NonAdmis: min={min(nonadmis_outputs):.4f}, max={max(nonadmis_outputs):.4f}, mean={np.mean(nonadmis_outputs):.4f}")
        
        # Vérifier la discrimination
        if max(admis_outputs) < min(nonadmis_outputs):
            gap = min(nonadmis_outputs) - max(admis_outputs)
            print(f"\n   ✅ BONNE DISCRIMINATION! Gap = {gap:.4f}")
            results[model_name] = ("EXCELLENT", gap)
        elif np.mean(admis_outputs) < np.mean(nonadmis_outputs):
            print(f"\n   ⚠️ Discrimination partielle")
            results[model_name] = ("PARTIEL", np.mean(nonadmis_outputs) - np.mean(admis_outputs))
        else:
            print(f"\n   ❌ PAS DE DISCRIMINATION")
            results[model_name] = ("MAUVAIS", 0)
            
    except Exception as e:
        print(f"   ❌ Erreur: {e}")
        results[model_name] = ("ERREUR", 0)

# Résumé
print("\n" + "=" * 70)
print("RÉSUMÉ - MEILLEURS MODÈLES")
print("=" * 70)

for model, (status, score) in sorted(results.items(), key=lambda x: x[1][1], reverse=True):
    size = os.path.getsize(os.path.join(BASE_DIR, model))/1024/1024
    print(f"   {status:10s} | {score:.4f} | {size:.2f} MB | {model}")
