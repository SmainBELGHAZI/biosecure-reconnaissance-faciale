"""
Script d'entraînement avec TensorFlow 2.14.0
Crée un modèle compatible avec TFLite 2.14.0 sur Android
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
print(f"TensorFlow version: {tf.__version__}")

# Vérifier que c'est bien TF 2.14
assert tf.__version__.startswith('2.14'), f"Erreur: TF {tf.__version__} au lieu de 2.14"

# Configuration
IMG_SIZE = 160
BATCH_SIZE = 16
EPOCHS = 15

# Chemins des données
BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
DATA_DIR = os.path.join(BASE_DIR, "IAImages")

# Charger les données
print("\n=== Chargement des données ===")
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

# Afficher les classes
class_names = train_ds.class_names
print(f"Classes: {class_names}")
print(f"0 = {class_names[0]}, 1 = {class_names[1]}")

# Optimiser le chargement
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Créer le modèle avec MobileNetV2
print("\n=== Création du modèle ===")

# Input layer
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

# Préprocessing (normalisation)
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)

# MobileNetV2 backbone
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet',
    pooling='avg'
)

# Geler les couches de base
base_model.trainable = False

x = base_model(x, training=False)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(1, activation='sigmoid', name='output')(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )
]

# Entraîner
print("\n=== Entraînement ===")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Évaluer
print("\n=== Évaluation finale ===")
loss, accuracy = model.evaluate(val_ds)
print(f"Accuracy: {accuracy*100:.2f}%")

# Sauvegarder le modèle en format H5 (compatible TF 2.14)
h5_path = os.path.join(BASE_DIR, "face_classifier_tf214.h5")
model.save(h5_path)
print(f"\nModèle H5 sauvegardé: {h5_path}")

# Convertir en TFLite
print("\n=== Conversion TFLite ===")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Sauvegarder le TFLite
tflite_path = os.path.join(BASE_DIR, "face_classifier_android.tflite")
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

# Taille du fichier
size_kb = os.path.getsize(tflite_path) / 1024
print(f"\nModèle TFLite sauvegardé: {tflite_path}")
print(f"Taille: {size_kb:.1f} KB")

# Vérifier le modèle
print("\n=== Vérification du modèle TFLite ===")
interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"Input: {input_details[0]['shape']} {input_details[0]['dtype']}")
print(f"Output: {output_details[0]['shape']} {output_details[0]['dtype']}")

print("\n=== SUCCÈS ===")
print(f"Le modèle TFLite est prêt: {tflite_path}")
print("Copiez-le dans: FaceAccessApp/app/src/main/assets/face_classifier.tflite")
