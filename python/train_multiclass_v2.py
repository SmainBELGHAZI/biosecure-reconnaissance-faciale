"""
Modèle de classification multi-classes AMÉLIORÉ
================================================
Avec équilibrage des classes et meilleure architecture
"""

import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import json
import shutil

print("=" * 60)
print("MODÈLE DE RECONNAISSANCE FACIALE AMÉLIORÉ")
print("=" * 60)

# Configuration
BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")
ASSETS_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\FaceAccessApp\app\src\main\assets"

INPUT_SIZE = 160

# 1. Préparer les données avec équilibrage
print("\n1. Préparation des données avec équilibrage...")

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

# Charger les données par classe
data_by_class = {}

# Personnes autorisées
for person_name in sorted(os.listdir(ADMIS_DIR)):
    person_dir = os.path.join(ADMIS_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue
    
    images = []
    for img_file in os.listdir(person_dir):
        if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            continue
        
        img_path = os.path.join(person_dir, img_file)
        face_img = preprocess_face(img_path)
        
        if face_img is not None:
            images.append(face_img)
    
    data_by_class[person_name] = images
    print(f"   - {person_name}: {len(images)} images")

# Inconnus - limiter au nombre d'images des personnes autorisées
max_per_class = max(len(imgs) for imgs in data_by_class.values())
inconnu_images = []
count = 0
for img_file in os.listdir(NON_ADMIS_DIR):
    if count >= max_per_class:  # Équilibrer
        break
    if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        continue
    
    img_path = os.path.join(NON_ADMIS_DIR, img_file)
    face_img = preprocess_face(img_path)
    
    if face_img is not None:
        inconnu_images.append(face_img)
        count += 1

data_by_class["Inconnu"] = inconnu_images
print(f"   - Inconnu: {len(inconnu_images)} images (limité pour équilibrage)")

# Créer le dataset
class_names = list(data_by_class.keys())
X = []
y = []

for class_idx, class_name in enumerate(class_names):
    for img in data_by_class[class_name]:
        X.append(img)
        y.append(class_idx)

X = np.array(X, dtype=np.float32)
y = np.array(y)

print(f"\n   Total: {len(X)} images, {len(class_names)} classes")
print(f"   Classes: {class_names}")

# Normaliser
X = X / 255.0

# Shuffle et split
indices = np.random.permutation(len(X))
X = X[indices]
y = y[indices]

split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

num_classes = len(class_names)
y_train_onehot = tf.keras.utils.to_categorical(y_train, num_classes)
y_val_onehot = tf.keras.utils.to_categorical(y_val, num_classes)

print(f"   Train: {len(X_train)}, Val: {len(X_val)}")

# 2. Créer le modèle avec architecture améliorée
print("\n2. Création du modèle amélioré...")

inputs = Input(shape=(INPUT_SIZE, INPUT_SIZE, 3))

base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_tensor=inputs,
    input_shape=(INPUT_SIZE, INPUT_SIZE, 3)
)

# Fine-tuning: dégeler plus de couches
for layer in base_model.layers[:-50]:
    layer.trainable = False
for layer in base_model.layers[-50:]:
    layer.trainable = True

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.5)(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
outputs = Dense(num_classes, activation='softmax', name='predictions')(x)

model = Model(inputs=inputs, outputs=outputs)

# Compiler avec class weights pour le déséquilibre résiduel
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = dict(enumerate(class_weights))
print(f"   Class weights: {class_weight_dict}")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 3. Data augmentation plus agressive
print("\n3. Entraînement avec data augmentation...")

from tensorflow.keras.preprocessing.image import ImageDataGenerator
datagen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    zoom_range=0.15,
    shear_range=0.1
)

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True, mode='max'),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
]

history = model.fit(
    datagen.flow(X_train, y_train_onehot, batch_size=32),
    epochs=100,
    validation_data=(X_val, y_val_onehot),
    callbacks=callbacks,
    class_weight=class_weight_dict,
    verbose=1
)

# 4. Évaluation
print("\n4. Évaluation du modèle...")

val_loss, val_acc = model.evaluate(X_val, y_val_onehot, verbose=0)
print(f"   Validation accuracy: {val_acc * 100:.1f}%")

y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
from sklearn.metrics import confusion_matrix, classification_report
cm = confusion_matrix(y_val, y_pred)

print("\n   Matrice de confusion:")
header = " ".join([f"{name[:6]:>6}" for name in class_names])
print(f"   {' '*6} {header}")
for i, row in enumerate(cm):
    print(f"   {class_names[i][:6]:>6} " + " ".join([f"{val:>6}" for val in row]))

print("\n   Rapport de classification:")
print(classification_report(y_val, y_pred, target_names=class_names))

# 5. Sauvegarder
print("\n5. Sauvegarde et conversion TFLite...")

# Convertir en TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

tflite_path = os.path.join(BASE_DIR, "face_recognition.tflite")
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

print(f"   ✅ Modèle TFLite: {tflite_path}")
print(f"   📦 Taille: {os.path.getsize(tflite_path) / 1024 / 1024:.2f} MB")

# 6. Vérifier TFLite
print("\n6. Vérification TFLite...")
interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

correct = 0
for i in range(len(X_val)):
    interpreter.set_tensor(input_details[0]['index'], X_val[i:i+1])
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0]
    if np.argmax(output) == y_val[i]:
        correct += 1

print(f"   Précision TFLite: {correct}/{len(X_val)} = {correct/len(X_val)*100:.1f}%")

# 7. Copier vers assets
print("\n7. Copie vers assets...")
shutil.copy(tflite_path, os.path.join(ASSETS_DIR, "face_recognition.tflite"))

config = {
    "input_size": INPUT_SIZE,
    "class_names": class_names,
    "num_classes": num_classes,
    "threshold": 0.6
}
with open(os.path.join(ASSETS_DIR, "face_recognition_config.json"), 'w') as f:
    json.dump(config, f, indent=2)

print("   ✅ Fichiers copiés!")

print("\n" + "=" * 60)
print(f"RÉSULTAT: Précision {val_acc*100:.1f}%")
print(f"Classes: {', '.join(class_names)}")
print("=" * 60)
