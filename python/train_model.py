"""
Script d'entraînement du modèle de classification de visages.
Entraîne un MobileNetV2 pour classifier Admis vs NonAdmis
et le convertit en TFLite compatible avec Android.
"""

import tensorflow as tf
import numpy as np
import os
from pathlib import Path

print(f"TensorFlow version: {tf.__version__}")

# ============================================================
# Configuration
# ============================================================
IMG_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 10

# Chemins
BASE_DIR = Path(r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone")
DATA_DIR = BASE_DIR / "IAImages"
OUTPUT_DIR = BASE_DIR

# ============================================================
# Chargement des données
# ============================================================
print("\n" + "=" * 60)
print("Chargement des données...")
print("=" * 60)

# Créer le dataset d'entraînement
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='binary'  # Admis=0, NonAdmis=1 ou inverse selon l'ordre alphabétique
)

# Créer le dataset de validation
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

# Afficher les classes
class_names = train_ds.class_names
print(f"Classes trouvées: {class_names}")
print(f"  - Index 0: {class_names[0]}")
print(f"  - Index 1: {class_names[1]}")

# Compter les images
train_count = sum(1 for _ in train_ds.unbatch())
val_count = sum(1 for _ in val_ds.unbatch())
print(f"Images d'entraînement: {train_count}")
print(f"Images de validation: {val_count}")

# ============================================================
# Prétraitement
# ============================================================
# Normalisation [0, 255] -> [0, 1]
normalization_layer = tf.keras.layers.Rescaling(1./255)

# Appliquer la normalisation
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# Optimisation des performances
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ============================================================
# Création du modèle
# ============================================================
print("\n" + "=" * 60)
print("Création du modèle MobileNetV2...")
print("=" * 60)

# Charger MobileNetV2 pré-entraîné
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet',
    pooling='avg'
)

# Geler les premières couches, débloquer les dernières
base_model.trainable = True
for layer in base_model.layers[:-30]:  # Geler tout sauf les 30 dernières couches
    layer.trainable = False

# Créer le modèle complet
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), batch_size=1, name='input')
x = base_model(inputs, training=False)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(1, activation='sigmoid', name='output')(x)

model = tf.keras.Model(inputs, outputs, name='face_classifier')

model.summary()

# Compiler
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ============================================================
# Entraînement
# ============================================================
print("\n" + "=" * 60)
print("Entraînement...")
print("=" * 60)

# Callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2
    )
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ============================================================
# Évaluation
# ============================================================
print("\n" + "=" * 60)
print("Évaluation...")
print("=" * 60)

loss, accuracy = model.evaluate(val_ds)
print(f"Loss: {loss:.4f}")
print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")

# ============================================================
# Sauvegarder le modèle Keras
# ============================================================
keras_path = OUTPUT_DIR / "face_classifier_trained.keras"
model.save(keras_path)
print(f"\n✓ Modèle Keras sauvegardé: {keras_path}")

# ============================================================
# Conversion TFLite
# ============================================================
print("\n" + "=" * 60)
print("Conversion TFLite...")
print("=" * 60)

# Convertir avec quantification dynamique pour réduire la taille
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]

tflite_model = converter.convert()

tflite_path = OUTPUT_DIR / "face_classifier_trained.tflite"
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

size_kb = len(tflite_model) / 1024
print(f"\n✓ Modèle TFLite sauvegardé: {tflite_path}")
print(f"  Taille: {size_kb:.1f} KB")

# ============================================================
# Test du modèle TFLite
# ============================================================
print("\n" + "=" * 60)
print("Test du modèle TFLite...")
print("=" * 60)

interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"Input: {input_details[0]['shape']} dtype={input_details[0]['dtype']}")
print(f"Output: {output_details[0]['shape']} dtype={output_details[0]['dtype']}")

# Test avec quelques images
print("\nTest sur quelques images de validation:")
for images, labels in val_ds.take(1):
    for i in range(min(5, len(images))):
        img = images[i:i+1].numpy()
        label = labels[i].numpy()
        
        interpreter.set_tensor(input_details[0]['index'], img)
        interpreter.invoke()
        pred = interpreter.get_tensor(output_details[0]['index'])[0][0]
        
        pred_class = "NonAdmis" if pred > 0.5 else "Admis"
        true_class = class_names[int(label)]
        
        print(f"  Image {i+1}: Prédit={pred_class} ({pred:.3f}), Vrai={true_class}")

# ============================================================
# Résumé
# ============================================================
print("\n" + "=" * 60)
print("RÉSUMÉ")
print("=" * 60)
print(f"""
Classes: {class_names}
  - Sortie < 0.5 → {class_names[0]}
  - Sortie > 0.5 → {class_names[1]}

Accuracy: {accuracy*100:.1f}%

Fichiers créés:
  - {keras_path.name}
  - {tflite_path.name} ({size_kb:.1f} KB)

Pour utiliser dans Android:
  1. Copiez '{tflite_path.name}' vers FaceAccessApp/app/src/main/assets/face_classifier.tflite
  2. Rebuild l'application
""")
