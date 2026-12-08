"""
Script pour convertir le modèle Keras en TFLite compatible avec Android TensorFlow Lite 2.14.0
"""

import tensorflow as tf
import os

print("="*70)
print("🔄 CONVERSION DU MODÈLE POUR COMPATIBILITÉ ANDROID")
print("="*70)
print(f"TensorFlow version: {tf.__version__}")

# Chercher le modèle Keras
model_files = ['face_classifier.keras', 'best_model.keras', 'admis_classifier.keras']
model_path = None

for f in model_files:
    if os.path.exists(f):
        model_path = f
        break

if model_path is None:
    print("❌ Aucun modèle Keras trouvé!")
    print("   Fichiers cherchés:", model_files)
    exit(1)

print(f"\n📂 Chargement du modèle: {model_path}")
model = tf.keras.models.load_model(model_path)

print("\n📋 Architecture du modèle:")
model.summary()

# Obtenir les dimensions d'entrée
input_shape = model.input_shape
print(f"\n📐 Input shape: {input_shape}")

# ============================================
# MÉTHODE 1: Conversion standard avec compatibilité
# ============================================
print("\n" + "="*70)
print("🔧 MÉTHODE 1: Conversion avec compatibilité stricte")
print("="*70)

try:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Configuration pour compatibilité maximale avec les anciennes versions
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS  # Uniquement les ops de base
    ]
    
    # Forcer float32 (pas de quantification qui pourrait causer des problèmes)
    converter.target_spec.supported_types = [tf.float32]
    
    # Désactiver les optimisations qui peuvent causer des incompatibilités
    converter._experimental_lower_tensor_list_ops = False
    
    tflite_model = converter.convert()
    
    output_file = 'face_classifier_android_compatible.tflite'
    with open(output_file, 'wb') as f:
        f.write(tflite_model)
    
    print(f"✅ Modèle sauvegardé: {output_file}")
    print(f"   Taille: {len(tflite_model) / 1024:.2f} KB")
    
except Exception as e:
    print(f"❌ Erreur méthode 1: {e}")

# ============================================
# MÉTHODE 2: Conversion via SavedModel (plus compatible)
# ============================================
print("\n" + "="*70)
print("🔧 MÉTHODE 2: Conversion via SavedModel")
print("="*70)

try:
    # Sauvegarder en format SavedModel
    saved_model_dir = 'temp_saved_model'
    model.export(saved_model_dir)
    print(f"   SavedModel créé: {saved_model_dir}")
    
    # Convertir depuis SavedModel
    converter2 = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    converter2.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter2.target_spec.supported_types = [tf.float32]
    
    tflite_model2 = converter2.convert()
    
    output_file2 = 'face_classifier_saved_model.tflite'
    with open(output_file2, 'wb') as f:
        f.write(tflite_model2)
    
    print(f"✅ Modèle sauvegardé: {output_file2}")
    print(f"   Taille: {len(tflite_model2) / 1024:.2f} KB")
    
    # Nettoyer
    import shutil
    shutil.rmtree(saved_model_dir, ignore_errors=True)
    
except Exception as e:
    print(f"❌ Erreur méthode 2: {e}")

# ============================================
# MÉTHODE 3: Conversion avec input shape fixe explicite
# ============================================
print("\n" + "="*70)
print("🔧 MÉTHODE 3: Conversion avec input shape fixe (160x160x3)")
print("="*70)

try:
    # Créer une fonction concrète avec input fixe
    @tf.function(input_signature=[tf.TensorSpec(shape=[1, 160, 160, 3], dtype=tf.float32)])
    def predict_fixed(input_tensor):
        return model(input_tensor, training=False)
    
    # Obtenir la fonction concrète
    concrete_func = predict_fixed.get_concrete_function()
    
    # Convertir
    converter3 = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
    converter3.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter3.target_spec.supported_types = [tf.float32]
    
    tflite_model3 = converter3.convert()
    
    output_file3 = 'face_classifier_fixed_shape.tflite'
    with open(output_file3, 'wb') as f:
        f.write(tflite_model3)
    
    print(f"✅ Modèle sauvegardé: {output_file3}")
    print(f"   Taille: {len(tflite_model3) / 1024:.2f} KB")
    
except Exception as e:
    print(f"❌ Erreur méthode 3: {e}")

# ============================================
# Test des modèles générés
# ============================================
print("\n" + "="*70)
print("🧪 TEST DES MODÈLES GÉNÉRÉS")
print("="*70)

import numpy as np

# Image de test aléatoire
test_image = np.random.rand(1, 160, 160, 3).astype(np.float32)

for tflite_file in ['face_classifier_android_compatible.tflite', 
                    'face_classifier_saved_model.tflite',
                    'face_classifier_fixed_shape.tflite']:
    if os.path.exists(tflite_file):
        try:
            interpreter = tf.lite.Interpreter(model_path=tflite_file)
            interpreter.allocate_tensors()
            
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            interpreter.set_tensor(input_details[0]['index'], test_image)
            interpreter.invoke()
            output = interpreter.get_tensor(output_details[0]['index'])
            
            print(f"\n✅ {tflite_file}")
            print(f"   Input shape: {input_details[0]['shape']}")
            print(f"   Output shape: {output_details[0]['shape']}")
            print(f"   Test output: {output[0]}")
            
        except Exception as e:
            print(f"\n❌ {tflite_file}: {e}")

print("\n" + "="*70)
print("📋 INSTRUCTIONS")
print("="*70)
print("""
1. Copiez un des fichiers .tflite générés dans:
   FaceAccessApp/app/src/main/assets/face_classifier.tflite

2. Essayez dans cet ordre de préférence:
   a) face_classifier_fixed_shape.tflite (le plus compatible)
   b) face_classifier_android_compatible.tflite
   c) face_classifier_saved_model.tflite

3. Rebuild l'application Android et testez
""")
