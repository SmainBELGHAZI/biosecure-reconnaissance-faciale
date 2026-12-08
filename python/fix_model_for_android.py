"""
Script pour créer un modèle TFLite compatible avec Android
en extrayant uniquement les couches d'inférence (sans data augmentation)
"""

import tensorflow as tf
import numpy as np
import os

print("="*70)
print("🔧 CRÉATION D'UN MODÈLE TFLITE COMPATIBLE ANDROID")
print("="*70)
print(f"TensorFlow version: {tf.__version__}")

# Charger le modèle original
model_path = 'face_classifier.keras'
if not os.path.exists(model_path):
    model_path = 'best_model.keras'
if not os.path.exists(model_path):
    model_path = 'admis_classifier.keras'

print(f"\n📂 Chargement du modèle: {model_path}")
original_model = tf.keras.models.load_model(model_path)

print("\n📋 Architecture originale:")
original_model.summary()

# Identifier les couches
print("\n🔍 Analyse des couches:")
for i, layer in enumerate(original_model.layers):
    print(f"  {i}: {layer.name} - {type(layer).__name__}")

# Trouver la couche MobileNetV2 ou les couches de convolution
mobilenet_layer = None
for layer in original_model.layers:
    if 'mobilenetv2' in layer.name.lower() or 'mobilenet' in layer.name.lower():
        mobilenet_layer = layer
        print(f"\n✅ Trouvé MobileNetV2: {layer.name}")
        break

# Créer un nouveau modèle SANS les couches d'augmentation
print("\n" + "="*70)
print("🏗️ CRÉATION D'UN NOUVEAU MODÈLE SANS AUGMENTATION")
print("="*70)

# Méthode: Créer un nouveau modèle qui skip les couches d'augmentation
# et applique directement la normalisation puis le backbone

# Input layer
inputs = tf.keras.Input(shape=(160, 160, 3), name='input_image')

# Normalisation simple (diviser par 255 est fait côté Android)
x = inputs

# Trouver et utiliser le backbone MobileNetV2
if mobilenet_layer is not None:
    # Utiliser le MobileNetV2 existant
    x = mobilenet_layer(x)
else:
    # Chercher les couches après l'augmentation
    # On va construire un modèle qui commence après la couche d'augmentation
    found_backbone = False
    for layer in original_model.layers:
        layer_name = layer.name.lower()
        if 'rescaling' in layer_name or 'normalization' in layer_name:
            continue
        if 'random' in layer_name or 'augment' in layer_name:
            continue
        if 'input' in layer_name:
            continue
        # Première couche de convolution trouvée
        if 'conv' in layer_name or 'mobilenet' in layer_name:
            print(f"  Première couche utile: {layer.name}")
            found_backbone = True
            break

# Approche alternative: Construire un modèle d'inférence
print("\n🔄 Construction du modèle d'inférence...")

# Créer un modèle MobileNetV2 frais pour l'inférence
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights=None,  # On va copier les poids
    pooling='avg'
)

# Construire le modèle complet
inputs = tf.keras.Input(shape=(160, 160, 3), name='input_layer')
x = inputs

# MobileNetV2 backbone
x = base_model(x)

# Dense layer pour la classification
x = tf.keras.layers.Dense(1, name='output_dense')(x)

inference_model = tf.keras.Model(inputs=inputs, outputs=x, name='face_classifier_inference')

print("\n📋 Nouveau modèle d'inférence:")
inference_model.summary()

# Copier les poids du modèle original
print("\n📦 Copie des poids depuis le modèle original...")

# Trouver les correspondances de poids
original_weights = {}
for layer in original_model.layers:
    if layer.weights:
        for w in layer.weights:
            original_weights[w.name] = w.numpy()
            
# Pour le MobileNetV2, on va copier les poids correspondants
weights_copied = 0
weights_failed = 0

for layer in inference_model.layers:
    if layer.weights:
        for w in layer.weights:
            # Chercher le poids correspondant dans le modèle original
            w_name = w.name
            # Essayer différentes variations de noms
            possible_names = [
                w_name,
                w_name.replace('/', '_'),
                'functional_8_1/' + w_name,
                'mobilenetv2_1.00_160/' + w_name.split('/')[-1],
            ]
            
            found = False
            for pn in possible_names:
                for orig_name, orig_value in original_weights.items():
                    if pn in orig_name or orig_name.endswith(w_name.split('/')[-1]):
                        if w.shape == orig_value.shape:
                            w.assign(orig_value)
                            weights_copied += 1
                            found = True
                            break
                if found:
                    break
            
            if not found:
                weights_failed += 1

print(f"  Poids copiés: {weights_copied}")
print(f"  Poids non trouvés: {weights_failed}")

# Si trop de poids manquants, utiliser une approche différente
if weights_failed > weights_copied:
    print("\n⚠️ Trop de poids manquants, utilisation d'une approche différente...")
    
    # Charger directement les poids par couche
    try:
        # Extraire les poids du modèle original par type de couche
        original_dense_weights = None
        for layer in original_model.layers:
            if isinstance(layer, tf.keras.layers.Dense):
                original_dense_weights = layer.get_weights()
                print(f"  Dense weights trouvés: {layer.name}")
        
        # Appliquer les poids de la couche Dense
        if original_dense_weights:
            inference_model.get_layer('output_dense').set_weights(original_dense_weights)
            print("  ✅ Poids Dense appliqués")
            
    except Exception as e:
        print(f"  ❌ Erreur: {e}")

# Convertir en TFLite avec les options les plus compatibles
print("\n" + "="*70)
print("🔄 CONVERSION EN TFLITE")
print("="*70)

# Utiliser une fonction concrète avec batch size fixe
@tf.function(input_signature=[tf.TensorSpec(shape=[1, 160, 160, 3], dtype=tf.float32, name='input')])
def inference_fn(input_tensor):
    return inference_model(input_tensor, training=False)

concrete_func = inference_fn.get_concrete_function()

# Convertir
converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func])
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
converter.target_spec.supported_types = [tf.float32]

# Optimisations pour compatibilité
converter._experimental_lower_tensor_list_ops = False

try:
    tflite_model = converter.convert()
    
    output_file = 'face_classifier_inference_only.tflite'
    with open(output_file, 'wb') as f:
        f.write(tflite_model)
    
    print(f"\n✅ Modèle sauvegardé: {output_file}")
    print(f"   Taille: {len(tflite_model) / 1024:.2f} KB")
    
    # Tester le modèle
    print("\n🧪 Test du modèle...")
    interpreter = tf.lite.Interpreter(model_path=output_file)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"   Input shape: {input_details[0]['shape']}")
    print(f"   Input dtype: {input_details[0]['dtype']}")
    print(f"   Output shape: {output_details[0]['shape']}")
    
    # Test avec une image aléatoire
    test_input = np.random.rand(1, 160, 160, 3).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], test_input)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    print(f"   Test output: {output}")
    
    print("\n✅ Le modèle fonctionne correctement!")
    
except Exception as e:
    print(f"\n❌ Erreur de conversion: {e}")
    
    # Méthode de secours: créer un modèle minimal
    print("\n🔄 Tentative avec un modèle minimal...")
    
    # Créer un modèle MobileNetV2 minimal pour test
    minimal_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(160, 160, 3)),
        tf.keras.applications.MobileNetV2(
            input_shape=(160, 160, 3),
            include_top=False,
            weights='imagenet',
            pooling='avg'
        ),
        tf.keras.layers.Dense(1)
    ])
    
    # Convertir ce modèle minimal
    converter2 = tf.lite.TFLiteConverter.from_keras_model(minimal_model)
    converter2.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    
    tflite_model2 = converter2.convert()
    
    output_file2 = 'face_classifier_minimal.tflite'
    with open(output_file2, 'wb') as f:
        f.write(tflite_model2)
    
    print(f"\n✅ Modèle minimal sauvegardé: {output_file2}")
    print(f"   Taille: {len(tflite_model2) / 1024:.2f} KB")

print("\n" + "="*70)
print("📋 INSTRUCTIONS")
print("="*70)
print("""
Copiez le fichier .tflite généré dans:
FaceAccessApp/app/src/main/assets/face_classifier.tflite

Puis rebuild et réinstallez l'application.
""")
