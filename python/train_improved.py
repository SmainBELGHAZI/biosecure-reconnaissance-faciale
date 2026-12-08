"""
Script d'entraînement amélioré avec data augmentation et fine-tuning
Pour augmenter la précision et la robustesse du modèle
"""

import tensorflow as tf
import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from datetime import datetime

print("=" * 70)
print("🚀 ENTRAÎNEMENT AMÉLIORÉ DU MODÈLE")
print("=" * 70)

# Configuration
IMG_SIZE = 160
CATEGORIES = ["Admis", "NonAdmis"]
DATA_DIR = "./IAImages"
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.0001

# Charger Haar Cascade
cascade_path = "./models/haarcascade_frontalface_default.xml"
if not os.path.exists(cascade_path):
    print("❌ haarcascade_frontalface_default.xml introuvable")
    exit(1)

face_cascade = cv2.CascadeClassifier(cascade_path)
print("✅ Haar Cascade chargé")

def extract_face(image_path, target_size=(160, 160)):
    """Extrait le visage d'une image"""
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) == 0:
        return None
    
    face = max(faces, key=lambda rect: rect[2] * rect[3])
    x, y, w, h = face
    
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
        print(f"⚠️ Dossier {category} introuvable")
        continue
    
    images = [f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
    print(f"\n   {category} : {len(images)} images")
    
    processed = 0
    for img_name in images:
        img_path = os.path.join(folder_path, img_name)
        face = extract_face(img_path)
        
        if face is not None:
            X.append(face)
            y.append(label_idx)
            processed += 1
    
    print(f"      ✅ {processed} visages extraits")

print(f"\n📊 TOTAL : {len(X)} images")
print(f"   Admis={y.count(0)}, NonAdmis={y.count(1)}")

if len(X) == 0:
    print("❌ Aucune donnée chargée")
    exit(1)

# Conversion et normalisation
X = np.array(X, dtype=np.float32) / 255.0
y = np.array(y, dtype=np.float32)

# Split train/validation/test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.15, random_state=42, stratify=y_train_val
)

print(f"\n🔀 Split des données :")
print(f"   Train      : {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
print(f"   Validation : {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)")
print(f"   Test       : {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")

# ✨ DATA AUGMENTATION pour augmenter la robustesse
print("\n✨ Configuration de la data augmentation...")
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),  # ±10°
    tf.keras.layers.RandomZoom(0.1),      # ±10% zoom
    tf.keras.layers.RandomContrast(0.2),  # Variations de contraste
    tf.keras.layers.RandomBrightness(0.2) # Variations de luminosité
])

# Créer le modèle avec MobileNetV2
print("\n🏗️ Construction du modèle...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights='imagenet'
)

# ⚡ AMÉLIORATION 1 : Débloquer les dernières couches pour fine-tuning
base_model.trainable = True
fine_tune_at = 100  # Débloquer à partir de la couche 100

for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

print(f"   Couches fine-tunées : {len([l for l in base_model.layers if l.trainable])}/{len(base_model.layers)}")

# Construction du modèle complet
inputs = tf.keras.Input(shape=(160, 160, 3))
x = data_augmentation(inputs)  # Ajouter l'augmentation
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)  # Dropout plus élevé
outputs = tf.keras.layers.Dense(1, name='classification')(x)  # Sortie logit

model = tf.keras.Model(inputs, outputs)

# ⚡ AMÉLIORATION 2 : Learning rate scheduler
lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=LEARNING_RATE,
    decay_steps=len(X_train) // BATCH_SIZE * 5,  # Decay tous les 5 epochs
    decay_rate=0.9
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
    loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
    metrics=['accuracy']
)

print("✅ Modèle créé avec data augmentation et fine-tuning")

# ⚡ AMÉLIORATION 3 : Callbacks pour optimiser l'entraînement
callbacks = [
    # Early stopping : arrête si pas d'amélioration
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    # Réduire le learning rate si plateau
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    ),
    # Sauvegarder le meilleur modèle
    tf.keras.callbacks.ModelCheckpoint(
        'best_model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# Entraînement
print("\n🎯 Début de l'entraînement avec améliorations...")
print(f"   Epochs : {EPOCHS}")
print(f"   Batch size : {BATCH_SIZE}")
print(f"   Learning rate initial : {LEARNING_RATE}")

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

# Charger le meilleur modèle
print("\n📥 Chargement du meilleur modèle...")
model = tf.keras.models.load_model('best_model.keras')

# Évaluation finale sur le test set
print("\n📊 Évaluation finale sur le test set...")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"   Loss     : {test_loss:.4f}")
print(f"   Accuracy : {test_acc*100:.2f}%")

# Analyse des prédictions
print("\n🔍 Analyse détaillée des prédictions...")
predictions = model.predict(X_test, verbose=0)
correct = 0
false_positives = 0  # NonAdmis classé Admis
false_negatives = 0  # Admis classé NonAdmis

for i in range(len(X_test)):
    logit = predictions[i][0]
    pred = 1 if logit > 0 else 0
    true = int(y_test[i])
    
    if pred == true:
        correct += 1
    elif pred == 0 and true == 1:  # Prédit Admis mais c'est NonAdmis
        false_positives += 1
    elif pred == 1 and true == 0:  # Prédit NonAdmis mais c'est Admis
        false_negatives += 1

print(f"   Précision globale : {correct}/{len(X_test)} ({correct/len(X_test)*100:.1f}%)")
print(f"   ⚠️ Faux positifs (danger!) : {false_positives}")
print(f"   ⚠️ Faux négatifs : {false_negatives}")

# Sauvegarder
print("\n💾 Sauvegarde des modèles...")
model.save('admis_classifier_improved.keras')
model.save('admis_classifier_improved.h5')

# Conversion TFLite
print("\n📲 Conversion en TensorFlow Lite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = []
tflite_model = converter.convert()

with open('admis_classifier_improved.tflite', 'wb') as f:
    f.write(tflite_model)

print("✅ admis_classifier_improved.tflite")

# Graphiques
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(history.history['accuracy'], label='Train', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation', linewidth=2)
plt.title('Accuracy', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
plt.plot(history.history['loss'], label='Train', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation', linewidth=2)
plt.title('Loss', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
if 'lr' in history.history:
    plt.plot(history.history['lr'], linewidth=2, color='green')
    plt.title('Learning Rate', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_improved.png', dpi=150)
print("\n✅ Graphique : training_improved.png")

print("\n" + "=" * 70)
print("✅ ENTRAÎNEMENT AMÉLIORÉ TERMINÉ !")
print("=" * 70)
print("\n📈 AMÉLIORATIONS APPLIQUÉES :")
print("   ✓ Data augmentation (flip, rotation, zoom, contraste, luminosité)")
print("   ✓ Fine-tuning des dernières couches de MobileNetV2")
print("   ✓ Learning rate scheduler avec decay exponentiel")
print("   ✓ Early stopping pour éviter l'overfitting")
print("   ✓ ReduceLROnPlateau pour adapter le learning rate")
print("   ✓ Sauvegarde du meilleur modèle automatique")
print("\n📦 Fichiers générés :")
print("   - admis_classifier_improved.tflite ← À utiliser dans l'app Android")
print("   - admis_classifier_improved.keras")
print("   - admis_classifier_improved.h5")
print("   - best_model.keras")
print("   - training_improved.png")
