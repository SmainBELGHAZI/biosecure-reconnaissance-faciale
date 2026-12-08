"""
Modèle de classification multi-classes pour reconnaissance faciale
===================================================================
Au lieu d'utiliser des embeddings + comparaison de distance,
nous entraînons un classifieur direct qui prédit:
- Flo, JC, Smain, Yassine (personnes autorisées)
- Inconnu (personne non autorisée)

Cette approche est plus simple et fonctionne bien avec TFLite.
"""

import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json
import shutil

print("=" * 60)
print("CRÉATION DU MODÈLE DE RECONNAISSANCE FACIALE MULTI-CLASSES")
print("=" * 60)

# Configuration
BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")
ASSETS_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\FaceAccessApp\app\src\main\assets"

INPUT_SIZE = 160
BATCH_SIZE = 32

# 1. Préparer les données
print("\n1. Préparation des données...")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def preprocess_face(image_path):
    """Prétraite une image: détecte le visage et redimensionne"""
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

# Charger les données
X = []
y = []
class_names = []

# Personnes autorisées
for person_name in sorted(os.listdir(ADMIS_DIR)):
    person_dir = os.path.join(ADMIS_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue
    
    class_idx = len(class_names)
    class_names.append(person_name)
    
    count = 0
    for img_file in os.listdir(person_dir):
        if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            continue
        
        img_path = os.path.join(person_dir, img_file)
        face_img = preprocess_face(img_path)
        
        if face_img is not None:
            X.append(face_img)
            y.append(class_idx)
            count += 1
    
    print(f"   - {person_name}: {count} images (classe {class_idx})")

# Classe "Inconnu" (NonAdmis)
class_idx = len(class_names)
class_names.append("Inconnu")

count = 0
for img_file in os.listdir(NON_ADMIS_DIR):
    if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        continue
    
    img_path = os.path.join(NON_ADMIS_DIR, img_file)
    face_img = preprocess_face(img_path)
    
    if face_img is not None:
        X.append(face_img)
        y.append(class_idx)
        count += 1

print(f"   - Inconnu: {count} images (classe {class_idx})")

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

# Convertir en one-hot
num_classes = len(class_names)
y_train_onehot = tf.keras.utils.to_categorical(y_train, num_classes)
y_val_onehot = tf.keras.utils.to_categorical(y_val, num_classes)

print(f"   Train: {len(X_train)}, Val: {len(X_val)}")

# 2. Créer le modèle
print("\n2. Création du modèle...")

# Input
inputs = Input(shape=(INPUT_SIZE, INPUT_SIZE, 3))

# MobileNetV2 backbone
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_tensor=inputs,
    input_shape=(INPUT_SIZE, INPUT_SIZE, 3)
)

# Geler les premières couches
for layer in base_model.layers[:-30]:
    layer.trainable = False
for layer in base_model.layers[-30:]:
    layer.trainable = True

# Tête de classification
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.2)(x)
outputs = Dense(num_classes, activation='softmax', name='predictions')(x)

model = Model(inputs=inputs, outputs=outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 3. Entraîner
print("\n3. Entraînement du modèle...")

# Data augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    zoom_range=0.1
)

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True, mode='max'),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]

history = model.fit(
    datagen.flow(X_train, y_train_onehot, batch_size=BATCH_SIZE),
    epochs=50,
    validation_data=(X_val, y_val_onehot),
    callbacks=callbacks,
    verbose=1
)

# 4. Évaluer
print("\n4. Évaluation du modèle...")

# Validation globale
val_loss, val_acc = model.evaluate(X_val, y_val_onehot, verbose=0)
print(f"   Validation accuracy: {val_acc * 100:.1f}%")

# Matrice de confusion
y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
from sklearn.metrics import confusion_matrix, classification_report
cm = confusion_matrix(y_val, y_pred)

print("\n   Matrice de confusion:")
print("   " + " ".join([f"{name[:6]:>6}" for name in class_names]))
for i, row in enumerate(cm):
    print(f"   {class_names[i][:6]:>6} " + " ".join([f"{val:>6}" for val in row]))

print("\n   Rapport de classification:")
print(classification_report(y_val, y_pred, target_names=class_names))

# 5. Sauvegarder le modèle
print("\n5. Sauvegarde du modèle...")

model_path = os.path.join(BASE_DIR, "face_recognition_model.keras")
model.save(model_path)
print(f"   ✅ Modèle Keras sauvegardé: {model_path}")

# 6. Convertir en TFLite
print("\n6. Conversion en TFLite...")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

tflite_path = os.path.join(BASE_DIR, "face_recognition.tflite")
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

print(f"   ✅ Modèle TFLite sauvegardé: {tflite_path}")
print(f"   📦 Taille: {os.path.getsize(tflite_path) / 1024 / 1024:.2f} MB")

# 7. Vérifier le modèle TFLite
print("\n7. Vérification du modèle TFLite...")

interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"   Input: {input_details[0]['shape']} {input_details[0]['dtype']}")
print(f"   Output: {output_details[0]['shape']} {output_details[0]['dtype']}")

# Test avec quelques images
correct = 0
total = 0
for i in range(len(X_val)):
    interpreter.set_tensor(input_details[0]['index'], X_val[i:i+1])
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0]
    
    pred_class = np.argmax(output)
    if pred_class == y_val[i]:
        correct += 1
    total += 1

print(f"   Précision TFLite: {correct}/{total} = {correct/total*100:.1f}%")

# 8. Copier vers Android assets
print("\n8. Copie vers les assets Android...")

# Copier le modèle
shutil.copy(tflite_path, os.path.join(ASSETS_DIR, "face_recognition.tflite"))
print(f"   ✅ face_recognition.tflite copié vers assets")

# Sauvegarder la configuration
config = {
    "input_size": INPUT_SIZE,
    "class_names": class_names,
    "num_classes": num_classes,
    "threshold": 0.5  # Seuil de confiance pour accepter une prédiction
}
config_path = os.path.join(ASSETS_DIR, "face_recognition_config.json")
with open(config_path, 'w') as f:
    json.dump(config, f, indent=2)
print(f"   ✅ face_recognition_config.json copié vers assets")

print("\n" + "=" * 60)
print("RÉSUMÉ")
print("=" * 60)
print(f"""
✅ Modèle de reconnaissance faciale multi-classes créé!

Classes: {', '.join(class_names)}
Précision validation: {val_acc * 100:.1f}%
Taille modèle: {os.path.getsize(tflite_path) / 1024 / 1024:.2f} MB

Fichiers créés dans assets:
  1. face_recognition.tflite
  2. face_recognition_config.json

Le modèle identifie directement la personne parmi:
  - Flo, JC, Smain, Yassine -> ACCÈS AUTORISÉ + Nom
  - Inconnu -> ACCÈS REFUSÉ
""")
