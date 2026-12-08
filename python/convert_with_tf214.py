"""
Script pour convertir le modèle Keras en TFLite avec TensorFlow 2.14.0
Ce script charge le modèle entraîné et le reconvertit en TFLite
compatible avec Android TFLite 2.14.0
"""

import tensorflow as tf
import numpy as np
import os

print(f"TensorFlow version: {tf.__version__}")

# Chemin du modèle
MODEL_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
KERAS_MODEL = os.path.join(MODEL_DIR, "face_classifier_trained.keras")
OUTPUT_TFLITE = os.path.join(MODEL_DIR, "face_classifier_android.tflite")

# Vérifier que le modèle existe
if not os.path.exists(KERAS_MODEL):
    print(f"Erreur: Le modèle {KERAS_MODEL} n'existe pas!")
    print("On va recréer le modèle depuis zéro...")
    
    # Créer le dataset
    DATA_DIR = os.path.join(MODEL_DIR, "IAImages")
    IMG_SIZE = 160
    BATCH_SIZE = 32
    
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode='binary'
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode='binary'
    )
    
    class_names = train_ds.class_names
    print(f"Classes: {class_names}")
    
    # Normalisation
    normalization_layer = tf.keras.layers.Rescaling(1./255)
    train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
    
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    # Créer le modèle
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet',
        pooling='avg'
    )
    
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        base_model,
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Entraîner
    print("\nEntraînement...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
        ]
    )
    
    # Évaluer
    loss, accuracy = model.evaluate(val_ds)
    print(f"\nAccuracy: {accuracy*100:.1f}%")
    
else:
    print(f"Chargement du modèle: {KERAS_MODEL}")
    model = tf.keras.models.load_model(KERAS_MODEL)
    print("Modèle chargé!")

model.summary()

# ============================================================
# Conversion TFLite
# ============================================================
print("\n" + "=" * 60)
print("Conversion TFLite avec TensorFlow 2.14.0...")
print("=" * 60)

# Convertir avec quantification dynamique
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]

tflite_model = converter.convert()

# Sauvegarder
with open(OUTPUT_TFLITE, 'wb') as f:
    f.write(tflite_model)

size_kb = len(tflite_model) / 1024
print(f"\n✓ Modèle TFLite sauvegardé: {OUTPUT_TFLITE}")
print(f"  Taille: {size_kb:.1f} KB")

# ============================================================
# Test du modèle TFLite
# ============================================================
print("\nTest du modèle TFLite...")

interpreter = tf.lite.Interpreter(model_path=OUTPUT_TFLITE)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"  Input: {input_details[0]['shape']} dtype={input_details[0]['dtype']}")
print(f"  Output: {output_details[0]['shape']} dtype={output_details[0]['dtype']}")

# Test avec une image aléatoire
test_input = np.random.rand(1, 160, 160, 3).astype(np.float32)
interpreter.set_tensor(input_details[0]['index'], test_input)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
print(f"  Test output: {output}")

print("\n✅ Conversion réussie!")
print(f"\nCopiez '{OUTPUT_TFLITE}' vers FaceAccessApp/app/src/main/assets/face_classifier.tflite")
