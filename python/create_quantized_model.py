"""
Script pour créer un modèle TFLite QUANTIFIÉ compatible Android.
La quantification dynamique réduit la taille et peut résoudre 
les problèmes de compatibilité.
"""

import tensorflow as tf
import numpy as np
import os

print(f"TensorFlow version: {tf.__version__}")

# ============================================================
# Créer le modèle MobileNetV2 avec quantification
# ============================================================

IMG_SIZE = 160

print("\nCréation du modèle MobileNetV2...")

# Charger MobileNetV2 pré-entraîné
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet',
    pooling='avg'
)
base_model.trainable = False

# Modèle complet
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), batch_size=1, name='input')
x = base_model(inputs)
outputs = tf.keras.layers.Dense(1, activation='sigmoid', name='output')(x)
model = tf.keras.Model(inputs, outputs, name='face_classifier')

# Charger les poids entraînés si disponibles
original_model_path = 'face_classifier.keras'
if os.path.exists(original_model_path):
    try:
        original_model = tf.keras.models.load_model(original_model_path)
        # Trouver la couche Dense originale
        for layer in original_model.layers:
            if isinstance(layer, tf.keras.layers.Dense) and layer.output_shape[-1] == 1:
                weights = layer.get_weights()
                model.get_layer('output').set_weights(weights)
                print("✓ Poids de la couche Dense chargés depuis le modèle original")
                break
    except Exception as e:
        print(f"Note: Impossible de charger les poids originaux: {e}")

model.summary()

# ============================================================
# Conversion avec quantification dynamique
# ============================================================
print("\n" + "=" * 60)
print("Conversion avec quantification dynamique...")
print("=" * 60)

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Quantification dynamique - réduit la taille et améliore compatibilité
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS  # Uniquement les ops TFLite natives
]

tflite_quantized = converter.convert()

output_path = 'face_classifier_quantized.tflite'
with open(output_path, 'wb') as f:
    f.write(tflite_quantized)

size_kb = len(tflite_quantized) / 1024
print(f"\n✓ {output_path} créé ({size_kb:.1f} KB)")

# Test du modèle quantifié
print("\nTest du modèle quantifié...")
interpreter = tf.lite.Interpreter(model_path=output_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"  Input: {input_details[0]['shape']} dtype={input_details[0]['dtype']}")
print(f"  Output: {output_details[0]['shape']} dtype={output_details[0]['dtype']}")

# Test avec une image
test_input = np.random.rand(1, 160, 160, 3).astype(np.float32)
interpreter.set_tensor(input_details[0]['index'], test_input)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
print(f"  Test output: {output}")

# ============================================================
# Conversion SANS quantification (poids float32)
# ============================================================
print("\n" + "=" * 60)
print("Conversion SANS quantification (float32)...")
print("=" * 60)

converter2 = tf.lite.TFLiteConverter.from_keras_model(model)
converter2.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
# Pas d'optimizations = float32

tflite_float = converter2.convert()

output_path2 = 'face_classifier_float32.tflite'
with open(output_path2, 'wb') as f:
    f.write(tflite_float)

size_kb2 = len(tflite_float) / 1024
print(f"\n✓ {output_path2} créé ({size_kb2:.1f} KB)")

# Test
interpreter2 = tf.lite.Interpreter(model_path=output_path2)
interpreter2.allocate_tensors()
print("✓ Modèle float32 chargé avec succès!")

# ============================================================
# Résumé
# ============================================================
print("\n" + "=" * 60)
print("RÉSUMÉ DES FICHIERS CRÉÉS")
print("=" * 60)

files = [
    ('face_classifier_quantized.tflite', 'Quantifié dynamique'),
    ('face_classifier_float32.tflite', 'Float32 standard'),
]

for filename, desc in files:
    if os.path.exists(filename):
        size = os.path.getsize(filename) / 1024
        print(f"  {filename}: {size:.1f} KB - {desc}")

print("""
INSTRUCTIONS:
1. Copiez 'face_classifier_float32.tflite' vers Android:
   app/src/main/assets/face_classifier.tflite

2. Si l'erreur persiste, essayez 'face_classifier_quantized.tflite'

3. Rebuild l'application dans Android Studio

NOTE: Ces modèles utilisent les poids ImageNet par défaut.
      Le modèle ne sera pas entraîné pour votre cas d'usage spécifique.
      Pour de meilleurs résultats, ré-entraînez avec vos données.
""")
