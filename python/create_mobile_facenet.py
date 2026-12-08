"""
Système de reconnaissance faciale avec MobileFaceNet
=====================================================
MobileFaceNet est un modèle léger (~5MB) spécialement conçu pour mobile,
pré-entraîné sur des millions de visages.

Nous utilisons les embeddings générés par keras-facenet (qui fonctionnent bien)
et créons un modèle simple basé sur le même principe mais convertible en TFLite.
"""

import os
import json
import numpy as np
from PIL import Image
import cv2
import tensorflow as tf

print("=" * 60)
print("CRÉATION DU MODÈLE FACENET OPTIMISÉ POUR MOBILE")
print("=" * 60)

# Chemins
BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "facenet_embeddings.json")

# 1. Charger les embeddings générés par le vrai FaceNet
print("\n1. Chargement des embeddings FaceNet...")
with open(EMBEDDINGS_PATH, 'r') as f:
    authorized_embeddings = json.load(f)

# Statistiques
for person_name, embeddings in authorized_embeddings.items():
    print(f"   - {person_name}: {len(embeddings)} embeddings (dim={len(embeddings[0])})")

# 2. Créer un fichier embeddings optimisé avec les centroïdes par personne
print("\n2. Création des centroïdes par personne...")
optimized_embeddings = {}
for person_name, embeddings in authorized_embeddings.items():
    # Calculer le centroïde (moyenne des embeddings)
    centroid = np.mean(embeddings, axis=0)
    # Normaliser
    centroid = centroid / np.linalg.norm(centroid)
    optimized_embeddings[person_name] = centroid.tolist()
    print(f"   - {person_name}: centroïde calculé (norme={np.linalg.norm(centroid):.4f})")

# Sauvegarder les embeddings optimisés
optimized_path = os.path.join(BASE_DIR, "facenet_centroids.json")
with open(optimized_path, 'w') as f:
    json.dump(optimized_embeddings, f)
print(f"\n   💾 Centroïdes sauvegardés: {optimized_path}")
print(f"   📦 Taille: {os.path.getsize(optimized_path) / 1024:.2f} KB")

# 3. Tester la discrimination avec les centroïdes
print("\n3. Test de discrimination avec les centroïdes...")

# Charger quelques embeddings de test
test_results = []
for person_name, embeddings in authorized_embeddings.items():
    # Prendre 5 embeddings aléatoires pour chaque personne
    sample_indices = np.random.choice(len(embeddings), min(5, len(embeddings)), replace=False)
    
    for idx in sample_indices:
        test_embedding = np.array(embeddings[idx])
        test_embedding = test_embedding / np.linalg.norm(test_embedding)
        
        # Trouver le centroïde le plus proche
        min_dist = float('inf')
        predicted_person = None
        
        for name, centroid in optimized_embeddings.items():
            centroid = np.array(centroid)
            # Distance euclidienne
            dist = np.linalg.norm(test_embedding - centroid)
            if dist < min_dist:
                min_dist = dist
                predicted_person = name
        
        correct = predicted_person == person_name
        test_results.append(correct)
        if not correct:
            print(f"   ❌ {person_name} prédit comme {predicted_person} (dist={min_dist:.3f})")

accuracy = np.mean(test_results) * 100
print(f"\n   ✅ Précision de reconnaissance: {accuracy:.1f}%")

# 4. Créer un modèle TFLite simple pour le prétraitement d'image
print("\n4. Création du modèle de prétraitement pour TFLite...")

# Puisque keras-facenet est trop lourd, utilisons une approche différente:
# Nous allons utiliser InceptionResNetV1 léger ou un modèle custom

# Créons d'abord un modèle basé sur EfficientNetB0 (plus léger)
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Input, Lambda
from tensorflow.keras.models import Model

print("   Création du modèle basé sur EfficientNetB0...")

# Input 160x160x3
input_shape = (160, 160, 3)
inputs = Input(shape=input_shape)

# Normalisation
x = Lambda(lambda x: x / 255.0)(inputs)

# EfficientNetB0 backbone (sans les poids ImageNet pour avoir un modèle plus petit)
# On va utiliser les poids pré-entraînés puis l'entraîner sur nos données
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_tensor=x,
    input_shape=input_shape
)

# Geler les couches du backbone
for layer in base_model.layers:
    layer.trainable = False

# Ajouter la tête pour les embeddings
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation=None, name='embeddings')(x)
# Normalisation L2
embeddings = Lambda(lambda x: tf.math.l2_normalize(x, axis=1), name='l2_normalize')(x)

model = Model(inputs=inputs, outputs=embeddings)
model.summary()

# 5. Entraîner le modèle sur nos données avec Triplet Loss
print("\n5. Préparation des données d'entraînement...")

# Charger les images
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def preprocess_face(image_path):
    """Prétraite une image pour le modèle"""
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
    
    face_img = cv2.resize(face_img, (160, 160))
    return face_img

# Collecter les données
print("   Chargement des images...")
X_train = []
y_train = []  # Labels (index de personne)
person_names = list(authorized_embeddings.keys())
person_to_idx = {name: idx for idx, name in enumerate(person_names)}

for person_name in person_names:
    person_dir = os.path.join(ADMIS_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue
    
    count = 0
    for img_file in os.listdir(person_dir):
        if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            continue
        if count >= 50:  # Limiter à 50 images par personne pour accélérer
            break
        
        img_path = os.path.join(person_dir, img_file)
        face_img = preprocess_face(img_path)
        if face_img is not None:
            X_train.append(face_img)
            y_train.append(person_to_idx[person_name])
            count += 1
    
    print(f"   - {person_name}: {count} images")

X_train = np.array(X_train, dtype=np.float32)
y_train = np.array(y_train)

print(f"\n   Total: {len(X_train)} images")

# 6. Entraîner avec Triplet Loss simplifié (utiliser les embeddings FaceNet comme cibles)
print("\n6. Entraînement du modèle avec les embeddings FaceNet comme référence...")

# Créer les embeddings cibles à partir de FaceNet
y_target = []
for i, label in enumerate(y_train):
    person_name = person_names[label]
    # Utiliser le centroïde comme cible
    y_target.append(optimized_embeddings[person_name])

y_target = np.array(y_target, dtype=np.float32)

# Compiler le modèle pour minimiser la distance avec les embeddings FaceNet
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='mse'  # Minimiser la distance avec les embeddings FaceNet
)

# Entraîner
print("   Entraînement en cours...")
history = model.fit(
    X_train, y_target,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# 7. Convertir en TFLite
print("\n7. Conversion en TFLite...")

# Sauvegarder le modèle Keras
model_path = os.path.join(BASE_DIR, "face_embedding_model.keras")
model.save(model_path)

# Convertir en TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
tflite_model = converter.convert()

tflite_path = os.path.join(BASE_DIR, "face_embedding.tflite")
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

print(f"   ✅ Modèle TFLite sauvegardé: {tflite_path}")
print(f"   📦 Taille: {os.path.getsize(tflite_path) / 1024 / 1024:.2f} MB")

# 8. Vérifier le modèle TFLite
print("\n8. Vérification du modèle TFLite...")
interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"   Input: {input_details[0]['shape']} {input_details[0]['dtype']}")
print(f"   Output: {output_details[0]['shape']} {output_details[0]['dtype']}")

# Test avec une image
test_face = X_train[0:1]
interpreter.set_tensor(input_details[0]['index'], test_face)
interpreter.invoke()
test_embedding = interpreter.get_tensor(output_details[0]['index'])[0]
print(f"   ✅ Test réussi! Embedding shape: {test_embedding.shape}")

# 9. Tester la reconnaissance
print("\n9. Test final de reconnaissance...")

correct = 0
total = 0

for i in range(len(X_train)):
    # Obtenir l'embedding
    interpreter.set_tensor(input_details[0]['index'], X_train[i:i+1])
    interpreter.invoke()
    embedding = interpreter.get_tensor(output_details[0]['index'])[0]
    
    # Trouver la personne la plus proche
    min_dist = float('inf')
    predicted = None
    for name, centroid in optimized_embeddings.items():
        dist = np.linalg.norm(embedding - np.array(centroid))
        if dist < min_dist:
            min_dist = dist
            predicted = name
    
    actual = person_names[y_train[i]]
    if predicted == actual:
        correct += 1
    total += 1

print(f"   Précision: {correct}/{total} = {correct/total*100:.1f}%")

# 10. Copier les fichiers vers assets
print("\n10. Copie vers les assets Android...")
import shutil

assets_dir = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\FaceAccessApp\app\src\main\assets"

# Copier le modèle TFLite
shutil.copy(tflite_path, os.path.join(assets_dir, "face_embedding.tflite"))
print(f"   ✅ face_embedding.tflite copié vers assets")

# Copier les centroïdes
shutil.copy(optimized_path, os.path.join(assets_dir, "facenet_centroids.json"))
print(f"   ✅ facenet_centroids.json copié vers assets")

print("\n" + "=" * 60)
print("TERMINÉ!")
print("=" * 60)
