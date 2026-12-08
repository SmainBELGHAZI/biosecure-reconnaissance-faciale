"""
Script pour générer FaceNet TFLite et embeddings avec TensorFlow 2.14.0
Compatible avec TFLite 2.14.0 sur Android
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import numpy as np
import json
from PIL import Image
import urllib.request
import zipfile

print(f"TensorFlow version: {tf.__version__}")

# Configuration
IMG_SIZE = 160
EMBEDDING_SIZE = 512
DISTANCE_THRESHOLD = 0.9

BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
DATA_DIR = os.path.join(BASE_DIR, "IAImages")
ADMIS_DIR = os.path.join(DATA_DIR, "Admis")

OUTPUT_TFLITE = os.path.join(BASE_DIR, "facenet_model.tflite")
OUTPUT_EMBEDDINGS = os.path.join(BASE_DIR, "authorized_embeddings.json")

print("=" * 70)
print("GÉNÉRATION FACENET + EMBEDDINGS")
print("=" * 70)

# ============================================
# 1. Créer un modèle FaceNet-like avec MobileNetV2
# ============================================
print("\n=== Création du modèle FaceNet-like ===")

# On utilise MobileNetV2 comme backbone pour générer des embeddings
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet',
    pooling='avg'
)

# Créer le modèle d'embedding
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name='input_image')

# Normaliser l'entrée [-1, 1]
x = tf.keras.layers.Rescaling(1./127.5, offset=-1)(inputs)

# Passer par MobileNetV2
x = base_model(x, training=False)

# Projeter vers l'espace d'embedding
x = tf.keras.layers.Dense(512, activation=None, name='embedding_projection')(x)

# Normalisation L2
outputs = tf.keras.layers.Lambda(
    lambda x: tf.math.l2_normalize(x, axis=1),
    name='l2_normalize'
)(x)

embedding_model = tf.keras.Model(inputs, outputs, name='facenet_mobilenet')
embedding_model.summary()

# ============================================
# 2. Convertir en TFLite
# ============================================
print("\n=== Conversion TFLite ===")

converter = tf.lite.TFLiteConverter.from_keras_model(embedding_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open(OUTPUT_TFLITE, 'wb') as f:
    f.write(tflite_model)

print(f"Modèle TFLite sauvegardé: {OUTPUT_TFLITE}")
print(f"Taille: {len(tflite_model) / 1024:.1f} KB")

# ============================================
# 3. Créer l'interpréteur pour générer les embeddings
# ============================================
print("\n=== Création de l'interpréteur TFLite ===")

interpreter = tf.lite.Interpreter(model_path=OUTPUT_TFLITE)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"Input: {input_details[0]['shape']}")
print(f"Output: {output_details[0]['shape']}")

def get_embedding_tflite(image_array):
    """Génère l'embedding pour une image en utilisant TFLite."""
    # Préparer l'input
    input_data = np.expand_dims(image_array.astype(np.float32), axis=0)
    
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    
    embedding = interpreter.get_tensor(output_details[0]['index'])
    return embedding[0]

# ============================================
# 4. Charger les images et générer les embeddings
# ============================================
print("\n=== Génération des embeddings pour les personnes autorisées ===")

# Charger Haar Cascade pour la détection de visages
haar_path = os.path.join(BASE_DIR, "haarcascade_frontalface_default.xml")
if not os.path.exists(haar_path):
    # Essayer dans models/
    haar_path = os.path.join(BASE_DIR, "models", "haarcascade_frontalface_default.xml")

if os.path.exists(haar_path):
    import cv2
    face_cascade = cv2.CascadeClassifier(haar_path)
    USE_HAAR = True
    print(f"Haar Cascade chargé: {haar_path}")
else:
    USE_HAAR = False
    print("Haar Cascade non trouvé, utilisation des images complètes")

def load_and_preprocess_image(image_path):
    """Charge et prétraite une image."""
    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        img_array = np.array(img, dtype=np.float32)
        return img_array
    except Exception as e:
        print(f"Erreur chargement {image_path}: {e}")
        return None

def extract_face_from_image(image_path):
    """Extrait un visage d'une image avec Haar Cascade ou retourne l'image complète."""
    try:
        if USE_HAAR:
            import cv2
            img = cv2.imread(image_path)
            if img is None:
                return None
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
            
            if len(faces) > 0:
                # Prendre le plus grand visage
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                # Ajouter marge
                margin = int(0.2 * max(w, h))
                x1 = max(0, x - margin)
                y1 = max(0, y - margin)
                x2 = min(img.shape[1], x + w + margin)
                y2 = min(img.shape[0], y + h + margin)
                face_img = img[y1:y2, x1:x2]
                face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                face_img = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
                return face_img.astype(np.float32)
        
        # Fallback: utiliser l'image complète
        return load_and_preprocess_image(image_path)
    except Exception as e:
        print(f"Erreur extraction {image_path}: {e}")
        return None

# Analyser le dossier Admis
print(f"\nAnalyse du dossier: {ADMIS_DIR}")

subdirs = [d for d in os.listdir(ADMIS_DIR) if os.path.isdir(os.path.join(ADMIS_DIR, d))]
print(f"Sous-dossiers trouvés: {subdirs}")

authorized_data = {
    'threshold': DISTANCE_THRESHOLD,
    'embedding_size': EMBEDDING_SIZE,
    'persons': {}
}

for person_name in subdirs:
    person_folder = os.path.join(ADMIS_DIR, person_name)
    print(f"\n📁 Traitement de: {person_name}")
    
    images = [f for f in os.listdir(person_folder) 
              if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    embeddings = []
    processed = 0
    
    for img_file in images:
        img_path = os.path.join(person_folder, img_file)
        face = extract_face_from_image(img_path)
        
        if face is not None:
            embedding = get_embedding_tflite(face)
            embeddings.append(embedding.tolist())
            processed += 1
    
    if embeddings:
        # Calculer l'embedding moyen
        mean_embedding = np.mean(embeddings, axis=0)
        mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)
        
        authorized_data['persons'][person_name] = {
            'mean_embedding': mean_embedding.tolist(),
            'all_embeddings': embeddings,
            'num_images': len(embeddings)
        }
        print(f"   ✅ {processed} images traitées, {len(embeddings)} embeddings générés")
    else:
        print(f"   ❌ Aucun visage trouvé")

# ============================================
# 5. Sauvegarder les embeddings
# ============================================
print("\n=== Sauvegarde des embeddings ===")

with open(OUTPUT_EMBEDDINGS, 'w') as f:
    json.dump(authorized_data, f, indent=2)

file_size = os.path.getsize(OUTPUT_EMBEDDINGS) / 1024
print(f"Embeddings sauvegardés: {OUTPUT_EMBEDDINGS}")
print(f"Taille: {file_size:.1f} KB")
print(f"Personnes autorisées: {list(authorized_data['persons'].keys())}")

# ============================================
# 6. Test de vérification
# ============================================
print("\n=== Test de vérification ===")

def euclidean_distance(emb1, emb2):
    return np.linalg.norm(np.array(emb1) - np.array(emb2))

def recognize_face(embedding, authorized_db, threshold):
    best_match = None
    best_distance = float('inf')
    
    for name, data in authorized_db['persons'].items():
        for stored_emb in data['all_embeddings']:
            dist = euclidean_distance(embedding, stored_emb)
            if dist < best_distance:
                best_distance = dist
                best_match = name
    
    is_authorized = best_distance < threshold
    return best_match, best_distance, is_authorized

# Test sur une image de chaque personne
print("\nTest sur les personnes autorisées:")
for person_name in list(authorized_data['persons'].keys())[:4]:
    person_folder = os.path.join(ADMIS_DIR, person_name)
    images = [f for f in os.listdir(person_folder) 
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if images:
        test_img = os.path.join(person_folder, images[0])
        face = extract_face_from_image(test_img)
        if face is not None:
            emb = get_embedding_tflite(face)
            match, dist, is_auth = recognize_face(emb, authorized_data, DISTANCE_THRESHOLD)
            status = "✅ ADMIS" if is_auth else "❌ REFUSÉ"
            print(f"  {person_name}: {status} (distance={dist:.3f}, match={match})")

# Test sur NonAdmis
print("\nTest sur les personnes non autorisées:")
non_admis_dir = os.path.join(DATA_DIR, "NonAdmis")
if os.path.exists(non_admis_dir):
    non_admis_files = [f for f in os.listdir(non_admis_dir) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:5]
    
    for img_file in non_admis_files:
        test_img = os.path.join(non_admis_dir, img_file)
        face = extract_face_from_image(test_img)
        if face is not None:
            emb = get_embedding_tflite(face)
            match, dist, is_auth = recognize_face(emb, authorized_data, DISTANCE_THRESHOLD)
            status = "❌ REFUSÉ" if not is_auth else "⚠️ ADMIS (erreur!)"
            print(f"  {img_file[:20]}: {status} (distance={dist:.3f})")

print("\n" + "=" * 70)
print("SUCCÈS!")
print("=" * 70)
print(f"\nFichiers générés:")
print(f"  1. {OUTPUT_TFLITE}")
print(f"  2. {OUTPUT_EMBEDDINGS}")
print(f"\nCopiez ces fichiers dans: FaceAccessApp/app/src/main/assets/")
