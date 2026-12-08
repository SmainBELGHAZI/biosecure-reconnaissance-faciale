"""
Script pour réentraîner le modèle avec 3 classes : Admis, NonAdmis, Inconnu
"""

import tensorflow as tf
import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

print("=" * 70)
print("🚀 ENTRAÎNEMENT MODÈLE 3 CLASSES : Admis, NonAdmis, Inconnu")
print("=" * 70)

# Configuration
IMG_SIZE = 160
CATEGORIES = ["Admis", "NonAdmis", "Inconnu"]
DATA_DIR = "./IAImages"

# Charger le détecteur de visages Haar Cascade
cascade_path = "./models/haarcascade_frontalface_default.xml"
if not os.path.exists(cascade_path):
    print("❌ Erreur : haarcascade_frontalface_default.xml introuvable")
    print("   Téléchargez-le depuis : https://github.com/opencv/opencv/blob/master/data/haarcascades/haarcascade_frontalface_default.xml")
    exit(1)

face_cascade = cv2.CascadeClassifier(cascade_path)
print("✅ Haar Cascade chargé")

def extract_face(image_path, target_size=(160, 160)):
    """Extrait le visage d'une image avec Haar Cascade"""
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )
    
    if len(faces) == 0:
        return None
    
    # Prendre le plus grand visage
    face = max(faces, key=lambda rect: rect[2] * rect[3])
    x, y, w, h = face
    
    # Ajouter une marge de 20%
    margin_x = int(w * 0.2)
    margin_y = int(h * 0.2)
    
    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)
    x2 = min(img.shape[1], x + w + margin_x)
    y2 = min(img.shape[0], y + h + margin_y)
    
    face_img = img[y1:y2, x1:x2]
    face_resized = cv2.resize(face_img, target_size)
    
    return face_resized

# Charger les données
print("\n📦 Chargement des données...")
X = []
y = []

for label_idx, category in enumerate(CATEGORIES):
    folder_path = os.path.join(DATA_DIR, category)
    
    if not os.path.exists(folder_path):
        print(f"⚠️ Dossier {category} introuvable : {folder_path}")
        continue
    
    images = [f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
    print(f"\n   {category} : {len(images)} images trouvées")
    
    processed = 0
    for img_name in images:
        img_path = os.path.join(folder_path, img_name)
        face = extract_face(img_path)
        
        if face is not None:
            X.append(face)
            y.append(label_idx)
            processed += 1
    
    print(f"      ✅ {processed} visages extraits avec succès")

print(f"\n📊 TOTAL : {len(X)} images avec visages détectés")
print(f"   Répartition : Admis={y.count(0)}, NonAdmis={y.count(1)}, Inconnu={y.count(2)}")

if len(X) == 0:
    print("❌ Aucune donnée chargée. Vérifiez vos dossiers.")
    exit(1)

# Conversion en arrays NumPy
X = np.array(X, dtype=np.float32) / 255.0  # Normalisation
y = np.array(y)

# Conversion en one-hot encoding pour 3 classes
y_onehot = tf.keras.utils.to_categorical(y, num_classes=3)

print(f"\n📐 Shape des données :")
print(f"   X : {X.shape}")
print(f"   y : {y_onehot.shape}")

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y_onehot, test_size=0.2, random_state=42, stratify=y
)

print(f"\n🔀 Split train/test :")
print(f"   Train : {X_train.shape[0]} images")
print(f"   Test  : {X_test.shape[0]} images")

# Créer le modèle avec MobileNetV2
print("\n🏗️ Construction du modèle MobileNetV2 avec 3 sorties...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(3, activation='softmax', name='classification')  # 3 classes avec softmax
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',  # Pour 3 classes
    metrics=['accuracy']
)

print("✅ Modèle créé")
model.summary()

# Entraînement
print("\n🎯 Début de l'entraînement...")

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=32,
    verbose=1
)

# Évaluation
print("\n📊 Évaluation sur le test set...")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"   Loss : {test_loss:.4f}")
print(f"   Accuracy : {test_acc*100:.2f}%")

# Sauvegarder le modèle Keras
print("\n💾 Sauvegarde du modèle...")
model.save('admis_classifier_3_classes.keras')
print("✅ admis_classifier_3_classes.keras")

model.save('admis_classifier_3_classes.h5')
print("✅ admis_classifier_3_classes.h5")

# Convertir en TFLite
print("\n📲 Conversion en TensorFlow Lite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = []  # Pas de quantization
tflite_model = converter.convert()

with open('admis_classifier_3_classes.tflite', 'wb') as f:
    f.write(tflite_model)
print("✅ admis_classifier_3_classes.tflite")

# Test du modèle
print("\n🧪 Test du modèle sur quelques exemples...")
predictions = model.predict(X_test[:5], verbose=0)

for i in range(5):
    pred_class = np.argmax(predictions[i])
    true_class = np.argmax(y_test[i])
    confidence = predictions[i][pred_class] * 100
    
    class_names = {0: "Admis", 1: "NonAdmis", 2: "Inconnu"}
    print(f"\n   Image {i+1} :")
    print(f"      Vrai     : {class_names[true_class]}")
    print(f"      Prédit   : {class_names[pred_class]} ({confidence:.1f}%)")
    print(f"      Scores   : Admis={predictions[i][0]:.3f}, NonAdmis={predictions[i][1]:.3f}, Inconnu={predictions[i][2]:.3f}")

# Afficher la courbe d'apprentissage
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history_3_classes.png')
print("\n✅ Graphique sauvegardé : training_history_3_classes.png")

print("\n" + "=" * 70)
print("✅ ENTRAÎNEMENT TERMINÉ !")
print("=" * 70)
print("\n📦 Fichiers générés :")
print("   - admis_classifier_3_classes.keras")
print("   - admis_classifier_3_classes.h5")
print("   - admis_classifier_3_classes.tflite")
print("   - training_history_3_classes.png")
print("\n📱 Prochaine étape : Remplacer le modèle dans l'app Android")
