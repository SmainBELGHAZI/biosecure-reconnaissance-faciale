"""
Créer un modèle TFLite compatible avec Android TFLite 2.14.0
en utilisant une conversion plus stricte
"""
import tensorflow as tf
import numpy as np

print("TensorFlow version:", tf.__version__)
print("="*60)

# Charger le modèle original
original_model = tf.keras.models.load_model('face_classifier.keras')

# Extraire les poids de la couche Dense finale
dense_layer = original_model.get_layer('classification')
dense_weights = dense_layer.get_weights()
print(f"Dense weights shape: {dense_weights[0].shape}, {dense_weights[1].shape}")

# Créer un nouveau modèle MobileNetV2 from scratch
print("\nCréation d'un nouveau modèle...")

# Input
inputs = tf.keras.Input(shape=(160, 160, 3), batch_size=1, name='input')

# MobileNetV2 backbone avec poids ImageNet (architecture identique)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights='imagenet',
    pooling='avg'
)

# Copier les poids du MobileNetV2 original
original_mobilenet = original_model.get_layer('mobilenetv2_1.00_160')
base_model.set_weights(original_mobilenet.get_weights())
print("✓ Poids MobileNetV2 copiés")

# Construire le modèle
x = base_model(inputs, training=False)
outputs = tf.keras.layers.Dense(1, name='output')(x)

model = tf.keras.Model(inputs, outputs, name='face_classifier')

# Copier les poids de la couche Dense
model.get_layer('output').set_weights(dense_weights)
print("✓ Poids Dense copiés")

model.summary()

# Test rapide
test_input = np.random.rand(1, 160, 160, 3).astype(np.float32)
keras_output = model.predict(test_input, verbose=0)
print(f"\nTest Keras: {keras_output}")

# Conversion TFLite avec options de compatibilité maximale
print("\n" + "="*60)
print("Conversion TFLite...")
print("="*60)

# Méthode 1: Conversion directe avec représentant de données
def representative_dataset():
    for _ in range(100):
        data = np.random.rand(1, 160, 160, 3).astype(np.float32)
        yield [data]

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Options pour compatibilité maximale
converter.optimizations = []  # Pas d'optimisation
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
converter.target_spec.supported_types = [tf.float32]

# Désactiver les fonctionnalités expérimentales
converter.experimental_new_converter = True
converter.experimental_new_quantizer = False

# Pas de quantification
converter._experimental_lower_tensor_list_ops = False

try:
    tflite_model = converter.convert()
    
    # Sauvegarder
    output_path = 'face_classifier_v2.tflite'
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    print(f"\n✓ Sauvegardé: {output_path}")
    print(f"  Taille: {len(tflite_model) / 1024:.1f} KB")
    
    # Tester le modèle TFLite
    print("\nTest du modèle TFLite...")
    interpreter = tf.lite.Interpreter(model_path=output_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"  Input: {input_details[0]['shape']} {input_details[0]['dtype']}")
    print(f"  Output: {output_details[0]['shape']} {output_details[0]['dtype']}")
    
    # Vérifier la signature du modèle
    print(f"\n  Input name: {input_details[0]['name']}")
    print(f"  Input index: {input_details[0]['index']}")
    
    interpreter.set_tensor(input_details[0]['index'], test_input)
    interpreter.invoke()
    tflite_output = interpreter.get_tensor(output_details[0]['index'])
    
    print(f"\n  Test TFLite: {tflite_output}")
    print(f"  Différence avec Keras: {abs(keras_output - tflite_output)}")
    
    print("\n✅ Modèle TFLite créé avec succès!")
    
except Exception as e:
    print(f"\n❌ Erreur: {e}")
    
    # Méthode alternative: SavedModel
    print("\nEssai avec SavedModel...")
    
    # Sauvegarder en SavedModel
    model.export('temp_saved_model')
    
    # Convertir depuis SavedModel
    converter2 = tf.lite.TFLiteConverter.from_saved_model('temp_saved_model')
    converter2.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    
    tflite_model2 = converter2.convert()
    
    with open('face_classifier_v2.tflite', 'wb') as f:
        f.write(tflite_model2)
    
    print(f"✓ Sauvegardé via SavedModel: face_classifier_v2.tflite")
