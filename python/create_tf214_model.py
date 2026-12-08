"""
Script pour créer un modèle TFLite compatible avec Android TFLite 2.14.0
Ce script crée un modèle MobileNetV2 simple SANS utiliser le modèle existant
pour éviter tout problème de compatibilité de format.

Le modèle sera un classificateur binaire (Admis/Non Admis) basé sur MobileNetV2.
"""

import tensorflow as tf
import numpy as np
import os

print(f"TensorFlow version: {tf.__version__}")
print("=" * 60)

# Configuration
IMG_SIZE = 160
NUM_CLASSES = 1  # Sortie binaire (sigmoid)

# Créer un modèle MobileNetV2 simple et propre
print("\nCréation d'un nouveau modèle MobileNetV2...")

# Charger MobileNetV2 pré-entraîné
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet',
    pooling='avg'  # GlobalAveragePooling intégré
)

# Créer le modèle complet
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name='input_image')
x = base_model(inputs, training=False)
outputs = tf.keras.layers.Dense(1, activation='sigmoid', name='output')(x)

model = tf.keras.Model(inputs, outputs, name='face_classifier')

model.summary()

# Compiler le modèle
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Test avec une image aléatoire
test_input = np.random.rand(1, IMG_SIZE, IMG_SIZE, 3).astype(np.float32)
keras_output = model.predict(test_input, verbose=0)
print(f"\nTest Keras: {keras_output}")

# Sauvegarder le modèle Keras
model.save('face_classifier_new.keras')
print("✓ Modèle Keras sauvegardé: face_classifier_new.keras")

# ============================================================
# Conversion TFLite - Méthode la plus compatible
# ============================================================
print("\n" + "=" * 60)
print("Conversion TFLite...")
print("=" * 60)

# Méthode 1: Conversion directe depuis le modèle Keras
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Options pour maximiser la compatibilité
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
converter.optimizations = []  # Pas d'optimisation pour éviter les problèmes
converter._experimental_lower_tensor_list_ops = False

# Convertir
tflite_model = converter.convert()

# Sauvegarder
output_path = 'face_classifier_tf214_compatible.tflite'
with open(output_path, 'wb') as f:
    f.write(tflite_model)

file_size = os.path.getsize(output_path) / 1024
print(f"\n✓ Sauvegardé: {output_path}")
print(f"  Taille: {file_size:.1f} KB")

# ============================================================
# Vérification du modèle TFLite
# ============================================================
print("\nVérification du modèle TFLite...")

interpreter = tf.lite.Interpreter(model_path=output_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"  Input shape: {input_details[0]['shape']}")
print(f"  Input dtype: {input_details[0]['dtype']}")
print(f"  Output shape: {output_details[0]['shape']}")
print(f"  Output dtype: {output_details[0]['dtype']}")

# Test du modèle TFLite
interpreter.set_tensor(input_details[0]['index'], test_input)
interpreter.invoke()
tflite_output = interpreter.get_tensor(output_details[0]['index'])

print(f"\n  Test TFLite: {tflite_output}")
print(f"  Différence avec Keras: {np.abs(keras_output - tflite_output)}")

# ============================================================
# Afficher les informations du modèle pour debug
# ============================================================
print("\n" + "=" * 60)
print("Informations du modèle TFLite:")
print("=" * 60)

# Lire le fichier et afficher quelques infos
with open(output_path, 'rb') as f:
    content = f.read()
    print(f"  Premiers octets (magic): {content[:4].hex()}")
    print(f"  Taille totale: {len(content)} bytes")

print("\n✅ Modèle TFLite créé avec succès!")
print("\nPour l'utiliser dans Android:")
print(f"  1. Copiez '{output_path}' vers app/src/main/assets/face_classifier.tflite")
print("  2. Rebuild l'application")
print("\nNOTE: Ce modèle utilise les poids ImageNet par défaut.")
print("      Pour de meilleurs résultats, vous devrez le ré-entraîner")
print("      avec vos données de visages Admis/Non Admis.")
