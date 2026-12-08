import tensorflow as tf
import numpy as np

print('='*60)
print('CREATION MODELE SANS DATA AUGMENTATION')
print('='*60)

# Charger le modele original
model = tf.keras.models.load_model('face_classifier.keras')

# Extraire les couches necessaires (sans data_augmentation)
input_layer = model.layers[0]  # input_layer_4
mobilenet = model.layers[2]    # mobilenetv2_1.00_160
gap = model.layers[3]          # global_average_pooling2d_1
dropout = model.layers[4]      # dropout_1
dense = model.layers[5]        # classification

# Creer nouveau modele
inputs = tf.keras.Input(shape=(160, 160, 3), name='input')
x = mobilenet(inputs)
x = gap(x)
# Skip dropout pour inference
x = dense(x)

inference_model = tf.keras.Model(inputs=inputs, outputs=x, name='face_classifier_inference')

print('\nNouveau modele:')
inference_model.summary()

# Sauvegarder en Keras
inference_model.save('face_classifier_no_augment.keras')
print('\nSauvegarde: face_classifier_no_augment.keras')

# Convertir en TFLite
print('\nConversion TFLite...')
converter = tf.lite.TFLiteConverter.from_keras_model(inference_model)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
converter.target_spec.supported_types = [tf.float32]

tflite_model = converter.convert()

with open('face_classifier_clean.tflite', 'wb') as f:
    f.write(tflite_model)

print(f'Sauvegarde: face_classifier_clean.tflite ({len(tflite_model)/1024:.1f} KB)')

# Test
print('\nTest du modele TFLite...')
interpreter = tf.lite.Interpreter(model_path='face_classifier_clean.tflite')
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print(f"Input: {input_details[0]['shape']}")
print(f"Output: {output_details[0]['shape']}")

test_img = np.random.rand(1, 160, 160, 3).astype(np.float32)
interpreter.set_tensor(input_details[0]['index'], test_img)
interpreter.invoke()
result = interpreter.get_tensor(output_details[0]['index'])
print(f'Test result: {result}')
print('\n✅ Modele pret!')
