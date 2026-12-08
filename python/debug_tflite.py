"""
Script de création d'un modèle TFLite compatible avec Android.
Utilise une approche de construction manuelle du graphe TFLite
pour garantir la compatibilité avec les anciennes versions de TFLite.
"""

import tensorflow as tf
import numpy as np
import os

print(f"TensorFlow version: {tf.__version__}")

# ============================================================
# Méthode alternative: Utiliser un modèle très simple d'abord
# pour tester si le problème vient du format ou du modèle
# ============================================================

print("\n" + "=" * 60)
print("Test 1: Création d'un modèle minimal")
print("=" * 60)

# Créer un modèle extrêmement simple
simple_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(160, 160, 3), batch_size=1),
    tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(1, activation='sigmoid')
], name='simple_classifier')

simple_model.summary()

# Conversion
converter = tf.lite.TFLiteConverter.from_keras_model(simple_model)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
tflite_simple = converter.convert()

with open('test_simple.tflite', 'wb') as f:
    f.write(tflite_simple)
print(f"✓ test_simple.tflite créé ({len(tflite_simple)/1024:.1f} KB)")

# Test
interpreter = tf.lite.Interpreter(model_path='test_simple.tflite')
interpreter.allocate_tensors()
print("✓ Modèle simple chargé avec succès!")

# ============================================================
# Méthode 2: SavedModel puis conversion
# ============================================================
print("\n" + "=" * 60)
print("Test 2: Via SavedModel")
print("=" * 60)

# Créer le modèle MobileNetV2
IMG_SIZE = 160

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet',
    pooling='avg'
)

# Geler les poids
base_model.trainable = False

# Modèle complet avec batch_size=1 fixé
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), batch_size=1, name='input')
x = base_model(inputs)
outputs = tf.keras.layers.Dense(1, activation='sigmoid', name='output')(x)
model = tf.keras.Model(inputs, outputs)

model.summary()

# Sauvegarder en SavedModel format
saved_model_dir = 'saved_model_temp'
tf.saved_model.save(model, saved_model_dir)
print(f"✓ SavedModel créé dans {saved_model_dir}")

# Convertir depuis SavedModel
converter2 = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
converter2.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]

# Essayer avec des options de compatibilité
try:
    tflite_model2 = converter2.convert()
    with open('face_classifier_savedmodel.tflite', 'wb') as f:
        f.write(tflite_model2)
    print(f"✓ face_classifier_savedmodel.tflite créé ({len(tflite_model2)/1024:.1f} KB)")
    
    # Test
    interpreter2 = tf.lite.Interpreter(model_path='face_classifier_savedmodel.tflite')
    interpreter2.allocate_tensors()
    
    input_details = interpreter2.get_input_details()
    output_details = interpreter2.get_output_details()
    print(f"  Input: {input_details[0]['shape']} {input_details[0]['dtype']}")
    print(f"  Output: {output_details[0]['shape']} {output_details[0]['dtype']}")
    
except Exception as e:
    print(f"✗ Erreur: {e}")

# ============================================================
# Méthode 3: Concrete Function avec signature explicite
# ============================================================
print("\n" + "=" * 60)
print("Test 3: Concrete Function")
print("=" * 60)

@tf.function(input_signature=[tf.TensorSpec(shape=[1, 160, 160, 3], dtype=tf.float32)])
def inference(input_tensor):
    return model(input_tensor, training=False)

concrete_func = inference.get_concrete_function()

converter3 = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func], model)
converter3.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]

try:
    tflite_model3 = converter3.convert()
    with open('face_classifier_concrete.tflite', 'wb') as f:
        f.write(tflite_model3)
    print(f"✓ face_classifier_concrete.tflite créé ({len(tflite_model3)/1024:.1f} KB)")
    
    # Test
    interpreter3 = tf.lite.Interpreter(model_path='face_classifier_concrete.tflite')
    interpreter3.allocate_tensors()
    print("✓ Modèle concrete function chargé avec succès!")
    
except Exception as e:
    print(f"✗ Erreur: {e}")

# ============================================================
# Afficher les versions et informations
# ============================================================
print("\n" + "=" * 60)
print("Informations de version")
print("=" * 60)
print(f"TensorFlow: {tf.__version__}")
print(f"NumPy: {np.__version__}")

# Lister les fichiers créés
print("\nFichiers TFLite créés:")
for f in ['test_simple.tflite', 'face_classifier_savedmodel.tflite', 'face_classifier_concrete.tflite']:
    if os.path.exists(f):
        size = os.path.getsize(f) / 1024
        print(f"  {f}: {size:.1f} KB")

print("\n" + "=" * 60)
print("RECOMMANDATION:")
print("=" * 60)
print("""
Le problème vient probablement d'une incompatibilité de format entre
TensorFlow 2.20.0 et TensorFlow Lite 2.14.0.

Solutions possibles:
1. Installer TensorFlow 2.14.0 dans un environnement virtuel séparé
   et reconvertir le modèle
   
2. Utiliser une version plus récente de TensorFlow Lite dans Android:
   - Essayez tensorflow-lite:2.16.1 si disponible
   
3. Utiliser Google ML Kit au lieu de TensorFlow Lite direct:
   - ML Kit gère automatiquement la compatibilité
   
4. Télécharger un modèle TFLite pré-converti depuis TensorFlow Hub
""")
