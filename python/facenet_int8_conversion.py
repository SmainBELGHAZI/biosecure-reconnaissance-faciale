"""
Quantification INT8 du vrai FaceNet
===================================
Applique la quantification INT8 pour réduire la taille à ~23 MB
"""

import os
import numpy as np
import cv2
import tensorflow as tf

print("=" * 70)
print("QUANTIFICATION INT8 DU VRAI FACENET")
print("=" * 70)

BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
saved_model_dir = os.path.join(BASE_DIR, "facenet_real_savedmodel")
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

# Créer un dataset représentatif pour la calibration
print("\n1. Création du dataset de calibration...")

calibration_images = []
count = 0
for person_name in os.listdir(ADMIS_DIR):
    person_dir = os.path.join(ADMIS_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue
    for img_file in os.listdir(person_dir)[:20]:  # 20 images par personne
        if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            continue
        img_path = os.path.join(person_dir, img_file)
        face_img = preprocess_face(img_path)
        if face_img is not None:
            calibration_images.append(face_img)
            count += 1

print(f"   {len(calibration_images)} images de calibration chargées")

def representative_dataset():
    for img in calibration_images:
        yield [np.expand_dims(img, axis=0).astype(np.float32)]

# Quantification INT8 complète
print("\n2. Conversion TFLite avec quantification INT8...")

converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
# Garder l'entrée/sortie en float32 pour la compatibilité
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.float32
converter.inference_output_type = tf.float32

tflite_model_int8 = converter.convert()

int8_path = os.path.join(BASE_DIR, "facenet_real_int8.tflite")
with open(int8_path, 'wb') as f:
    f.write(tflite_model_int8)

print(f"   ✅ TFLite INT8: {int8_path}")
print(f"   Taille: {os.path.getsize(int8_path)/1024/1024:.2f} MB")

# Quantification dynamique (alternative plus simple)
print("\n3. Conversion TFLite avec quantification dynamique...")

converter2 = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
converter2.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model_dynamic = converter2.convert()

dynamic_path = os.path.join(BASE_DIR, "facenet_real_dynamic.tflite")
with open(dynamic_path, 'wb') as f:
    f.write(tflite_model_dynamic)

print(f"   ✅ TFLite Dynamic: {dynamic_path}")
print(f"   Taille: {os.path.getsize(dynamic_path)/1024/1024:.2f} MB")

# Vérifier les modèles
print("\n4. Vérification des modèles...")

for path, name in [(int8_path, "INT8"), (dynamic_path, "Dynamic")]:
    try:
        interpreter = tf.lite.Interpreter(model_path=path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Test
        test_input = np.random.randn(1, 160, 160, 3).astype(np.float32)
        interpreter.set_tensor(input_details[0]['index'], test_input)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        
        print(f"   ✅ {name}: Input {input_details[0]['shape']}, Output {output_details[0]['shape']}")
    except Exception as e:
        print(f"   ❌ {name}: {e}")

# Comparaison des tailles
print("\n" + "=" * 70)
print("RÉSUMÉ DES TAILLES")
print("=" * 70)

fp16_path = os.path.join(BASE_DIR, "facenet_real_fp16.tflite")
if os.path.exists(fp16_path):
    print(f"   FP16:     {os.path.getsize(fp16_path)/1024/1024:.2f} MB")
print(f"   INT8:     {os.path.getsize(int8_path)/1024/1024:.2f} MB")
print(f"   Dynamic:  {os.path.getsize(dynamic_path)/1024/1024:.2f} MB")
