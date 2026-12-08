"""
================================================================================
PROJET RECONNAISSANCE FACIALE - ADMIS / NON ADMIS
================================================================================
Objectif: Entraîner un modèle qui reconnaît les personnes du dataset comme "Admis"
          et rejette toutes les autres personnes comme "Non Admis"

Dataset:
  - Admis: Flo, JC, Smain, Yassine (personnes autorisées)
  - NonAdmis: Autres personnes (à rejeter)

Sortie: Modèle TFLite compatible Android
================================================================================
"""

import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split

# ==============================================================================
# CONFIGURATION
# ==============================================================================
print("=" * 70)
print("PROJET RECONNAISSANCE FACIALE - NOUVEAU DÉPART")
print("=" * 70)

# Chemins
BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")
OUTPUT_DIR = os.path.join(BASE_DIR, "nouveau_projet")

# Paramètres du modèle
IMG_SIZE = 224  # Taille d'entrée pour MobileNetV2
BATCH_SIZE = 32
EPOCHS = 30

# Créer le dossier de sortie
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Détecteur de visages
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ==============================================================================
# FONCTIONS UTILITAIRES
# ==============================================================================

def detect_and_crop_face(image_path, target_size=IMG_SIZE):
    """Détecte et extrait le visage d'une image"""
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # Convertir en RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Détecter les visages
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) == 0:
        # Pas de visage détecté, utiliser l'image entière
        face_img = img_rgb
    else:
        # Prendre le plus grand visage
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        # Ajouter une marge
        margin = int(0.2 * max(w, h))
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(img_rgb.shape[1], x + w + margin)
        y2 = min(img_rgb.shape[0], y + h + margin)
        face_img = img_rgb[y1:y2, x1:x2]
    
    # Redimensionner
    face_img = cv2.resize(face_img, (target_size, target_size))
    
    return face_img

def load_dataset():
    """Charge et prépare le dataset"""
    images = []
    labels = []  # 0 = Admis, 1 = NonAdmis
    
    print("\n" + "=" * 70)
    print("CHARGEMENT DU DATASET")
    print("=" * 70)
    
    # Charger les images des personnes ADMISES
    print("\n📁 Chargement des personnes ADMISES...")
    admis_count = 0
    for person_name in os.listdir(ADMIS_DIR):
        person_dir = os.path.join(ADMIS_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue
        
        person_count = 0
        for img_file in os.listdir(person_dir):
            if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue
            
            img_path = os.path.join(person_dir, img_file)
            face_img = detect_and_crop_face(img_path)
            
            if face_img is not None:
                images.append(face_img)
                labels.append(0)  # 0 = Admis
                person_count += 1
        
        print(f"   ✅ {person_name}: {person_count} images")
        admis_count += person_count
    
    print(f"\n   Total ADMIS: {admis_count} images")
    
    # Charger les images des personnes NON ADMISES
    print("\n📁 Chargement des personnes NON ADMISES...")
    non_admis_count = 0
    
    # Limiter le nombre pour équilibrer le dataset (max 2x les admis)
    max_non_admis = min(admis_count * 2, 1500)
    
    for img_file in os.listdir(NON_ADMIS_DIR):
        if non_admis_count >= max_non_admis:
            break
        if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            continue
        
        img_path = os.path.join(NON_ADMIS_DIR, img_file)
        face_img = detect_and_crop_face(img_path)
        
        if face_img is not None:
            images.append(face_img)
            labels.append(1)  # 1 = NonAdmis
            non_admis_count += 1
    
    print(f"   Total NON ADMIS: {non_admis_count} images")
    
    # Convertir en numpy arrays
    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.float32)
    
    # Normaliser les images [0, 255] -> [0, 1]
    X = X / 255.0
    
    print(f"\n📊 Dataset final:")
    print(f"   - Total: {len(X)} images")
    print(f"   - Admis: {np.sum(y == 0)} ({100*np.sum(y==0)/len(y):.1f}%)")
    print(f"   - NonAdmis: {np.sum(y == 1)} ({100*np.sum(y==1)/len(y):.1f}%)")
    
    return X, y

# ==============================================================================
# CRÉATION DU MODÈLE
# ==============================================================================

def create_model():
    """Crée le modèle basé sur MobileNetV2"""
    print("\n" + "=" * 70)
    print("CRÉATION DU MODÈLE")
    print("=" * 70)
    
    # Charger MobileNetV2 pré-entraîné (sans la couche de classification)
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Geler les couches du modèle de base (au début)
    base_model.trainable = False
    
    # Ajouter nos couches de classification
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    # Sortie: 1 neurone avec sigmoid (0=Admis, 1=NonAdmis)
    output = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=base_model.input, outputs=output)
    
    # Compiler le modèle
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"   ✅ Modèle créé")
    print(f"   - Paramètres totaux: {model.count_params():,}")
    print(f"   - Architecture: MobileNetV2 + Dense(128) + Dense(1)")
    
    return model, base_model

# ==============================================================================
# ENTRAÎNEMENT
# ==============================================================================

def train_model(model, base_model, X_train, y_train, X_val, y_val):
    """Entraîne le modèle en deux phases"""
    print("\n" + "=" * 70)
    print("ENTRAÎNEMENT DU MODÈLE")
    print("=" * 70)
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
    ]
    
    # Phase 1: Entraîner seulement les nouvelles couches
    print("\n📈 Phase 1: Entraînement des couches supérieures...")
    history1 = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=10,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    
    # Phase 2: Fine-tuning (dégeler les dernières couches de MobileNetV2)
    print("\n📈 Phase 2: Fine-tuning...")
    base_model.trainable = True
    
    # Geler les premières couches, dégeler les dernières
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    # Recompiler avec un learning rate plus faible
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    history2 = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    
    return history1, history2

# ==============================================================================
# ÉVALUATION
# ==============================================================================

def evaluate_model(model, X_test, y_test):
    """Évalue le modèle sur le jeu de test"""
    print("\n" + "=" * 70)
    print("ÉVALUATION DU MODÈLE")
    print("=" * 70)
    
    # Prédictions
    y_pred_proba = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    # Métriques
    accuracy = np.mean(y_pred == y_test)
    
    # Matrice de confusion
    tp = np.sum((y_test == 0) & (y_pred == 0))  # Admis correctement acceptés
    fn = np.sum((y_test == 0) & (y_pred == 1))  # Admis incorrectement refusés
    tn = np.sum((y_test == 1) & (y_pred == 1))  # NonAdmis correctement refusés
    fp = np.sum((y_test == 1) & (y_pred == 0))  # NonAdmis incorrectement acceptés
    
    print(f"\n📊 Résultats:")
    print(f"   - Accuracy: {accuracy*100:.1f}%")
    print(f"\n   Matrice de confusion:")
    print(f"   ┌────────────┬──────────┬──────────┐")
    print(f"   │            │ Prédit   │ Prédit   │")
    print(f"   │            │ Admis    │ NonAdmis │")
    print(f"   ├────────────┼──────────┼──────────┤")
    print(f"   │ Réel Admis │ {tp:^8} │ {fn:^8} │")
    print(f"   │ Réel Non   │ {fp:^8} │ {tn:^8} │")
    print(f"   └────────────┴──────────┴──────────┘")
    
    # Taux
    admis_accept_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
    non_admis_reject_rate = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print(f"\n   - Taux d'acceptation des Admis: {admis_accept_rate*100:.1f}%")
    print(f"   - Taux de rejet des NonAdmis: {non_admis_reject_rate*100:.1f}%")
    
    return {
        'accuracy': accuracy,
        'admis_accept_rate': admis_accept_rate,
        'non_admis_reject_rate': non_admis_reject_rate
    }

# ==============================================================================
# EXPORT TFLITE
# ==============================================================================

def export_to_tflite(model):
    """Exporte le modèle au format TFLite pour Android"""
    print("\n" + "=" * 70)
    print("EXPORT TFLITE POUR ANDROID")
    print("=" * 70)
    
    # Sauvegarder en SavedModel d'abord
    saved_model_path = os.path.join(OUTPUT_DIR, "saved_model")
    model.save(saved_model_path, save_format='tf')
    print(f"   ✅ SavedModel sauvegardé")
    
    # Convertir en TFLite
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    tflite_model = converter.convert()
    
    # Sauvegarder
    tflite_path = os.path.join(OUTPUT_DIR, "face_classifier.tflite")
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    tflite_size = os.path.getsize(tflite_path) / (1024 * 1024)
    print(f"   ✅ TFLite: {tflite_path}")
    print(f"   📦 Taille: {tflite_size:.2f} MB")
    
    # Vérifier le modèle TFLite
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"\n   📋 Spécifications TFLite:")
    print(f"      - Input: {input_details[0]['shape']} ({input_details[0]['dtype']})")
    print(f"      - Output: {output_details[0]['shape']} ({output_details[0]['dtype']})")
    
    return tflite_path

# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    # 1. Charger le dataset
    X, y = load_dataset()
    
    # 2. Diviser en train/val/test
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    print(f"\n📊 Division du dataset:")
    print(f"   - Train: {len(X_train)} images")
    print(f"   - Validation: {len(X_val)} images")
    print(f"   - Test: {len(X_test)} images")
    
    # 3. Créer le modèle
    model, base_model = create_model()
    
    # 4. Entraîner
    history1, history2 = train_model(model, base_model, X_train, y_train, X_val, y_val)
    
    # 5. Évaluer
    results = evaluate_model(model, X_test, y_test)
    
    # 6. Exporter en TFLite
    tflite_path = export_to_tflite(model)
    
    # 7. Sauvegarder le modèle Keras
    keras_path = os.path.join(OUTPUT_DIR, "face_classifier.keras")
    model.save(keras_path)
    print(f"\n   ✅ Modèle Keras: {keras_path}")
    
    # Résumé final
    print("\n" + "=" * 70)
    print("✅ ENTRAÎNEMENT TERMINÉ")
    print("=" * 70)
    print(f"""
Fichiers générés dans: {OUTPUT_DIR}
  - face_classifier.tflite (pour Android)
  - face_classifier.keras (pour Python)

Performance:
  - Accuracy: {results['accuracy']*100:.1f}%
  - Admis acceptés: {results['admis_accept_rate']*100:.1f}%
  - NonAdmis rejetés: {results['non_admis_reject_rate']*100:.1f}%

Pour utiliser sur Android:
  1. Copiez face_classifier.tflite dans app/src/main/assets/
  2. Input: Image 224x224 RGB normalisée [0,1]
  3. Output: 0 = Admis, 1 = NonAdmis (seuil 0.5)
""")
