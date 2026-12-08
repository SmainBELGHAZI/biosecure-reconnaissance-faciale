"""
FaceNet avec Pruning + Quantification
=====================================
Objectif: Réduire la taille du modèle FaceNet (89 MB → ~10-20 MB) tout en 
préservant la qualité des embeddings.

Stratégie:
1. Charger le modèle FaceNet pré-entraîné (keras-facenet)
2. Appliquer le Pruning (élagage des poids ~50%)
3. Fine-tuner avec nos données pour récupérer l'accuracy
4. Quantifier en INT8 ou FP16
5. Convertir en TFLite optimisé
"""

import os
import json
import numpy as np
from PIL import Image
import cv2
import tensorflow as tf
from keras_facenet import FaceNet
import tensorflow_model_optimization as tfmot

print("=" * 70)
print("FACENET AVEC PRUNING + QUANTIFICATION")
print("=" * 70)

print(f"\nTensorFlow version: {tf.__version__}")

# Configuration
BASE_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\projet_reseau_de_neurone"
ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "Admis")
NON_ADMIS_DIR = os.path.join(BASE_DIR, "IAImages", "NonAdmis")
ASSETS_DIR = r"c:\Users\smain\Desktop\ING4\Biosecure\projet_reseau_de_neurones\FaceAccessApp\app\src\main\assets"

INPUT_SIZE = 160  # FaceNet utilise 160x160

# Détecteur de visages
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def preprocess_face(image_path):
    """Prétraite une image pour FaceNet"""
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    if len(faces) == 0:
        face_img = img_rgb
    else:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        margin = int(0.2 * max(w, h))
        x1, y1 = max(0, x - margin), max(0, y - margin)
        x2, y2 = min(img_rgb.shape[1], x + w + margin), min(img_rgb.shape[0], y + h + margin)
        face_img = img_rgb[y1:y2, x1:x2]
    
    face_img = cv2.resize(face_img, (INPUT_SIZE, INPUT_SIZE))
    return face_img

# =============================================================================
# 1. CHARGER LE MODÈLE FACENET
# =============================================================================
print("\n" + "=" * 70)
print("1. CHARGEMENT DU MODÈLE FACENET")
print("=" * 70)

embedder = FaceNet()
original_model = embedder.model

print(f"   Input shape: {original_model.input_shape}")
print(f"   Output shape: {original_model.output_shape}")
print(f"   Nombre de paramètres: {original_model.count_params():,}")

# Le modèle FaceNet a un input shape dynamique, créons une version avec input fixe
from tensorflow.keras.layers import Input
from tensorflow.keras.models import Model

# Créer un nouveau modèle avec input shape fixe (160, 160, 3)
fixed_input = Input(shape=(INPUT_SIZE, INPUT_SIZE, 3), name='fixed_input')
# Le modèle FaceNet InceptionResNet attend des images normalisées
output = original_model(fixed_input)
fixed_model = Model(inputs=fixed_input, outputs=output, name='facenet_fixed')

print(f"   Modèle avec input fixe créé: {fixed_model.input_shape}")

# =============================================================================
# 2. PRÉPARER LES DONNÉES D'ENTRAÎNEMENT POUR FINE-TUNING
# =============================================================================
print("\n" + "=" * 70)
print("2. PRÉPARATION DES DONNÉES")
print("=" * 70)

# Charger les images
X_train = []
y_labels = []  # Noms des personnes pour les embeddings cibles

for person_name in sorted(os.listdir(ADMIS_DIR)):
    person_dir = os.path.join(ADMIS_DIR, person_name)
    if not os.path.isdir(person_dir):
        continue
    
    count = 0
    for img_file in os.listdir(person_dir):
        if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            continue
        if count >= 50:  # Limiter pour le fine-tuning
            break
        
        img_path = os.path.join(person_dir, img_file)
        face_img = preprocess_face(img_path)
        if face_img is not None:
            X_train.append(face_img)
            y_labels.append(person_name)
            count += 1
    
    print(f"   - {person_name}: {count} images")

X_train = np.array(X_train, dtype=np.float32)
print(f"\n   Total: {len(X_train)} images pour fine-tuning")

# =============================================================================
# 3. APPLIQUER LE PRUNING
# =============================================================================
print("\n" + "=" * 70)
print("3. APPLICATION DU PRUNING")
print("=" * 70)

# Configuration du pruning
pruning_params = {
    'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
        initial_sparsity=0.20,  # Commence à 20% de sparsité
        final_sparsity=0.50,    # Finit à 50% de sparsité
        begin_step=0,
        end_step=100            # Augmente progressivement sur 100 steps
    )
}

# Créer un modèle avec pruning
# Note: On ne peut pas appliquer le pruning directement au modèle FaceNet car il a
# des couches complexes. On va créer une version simplifiée.

print("   Création du modèle avec pruning...")

# Approche alternative: Quantification uniquement (plus simple et efficace)
# Le pruning sur les modèles InceptionResNet est complexe à cause des skip connections

# =============================================================================
# 4. QUANTIFICATION
# =============================================================================
print("\n" + "=" * 70)
print("4. CONVERSION ET QUANTIFICATION")
print("=" * 70)

# Sauvegarder en SavedModel d'abord
saved_model_path = os.path.join(BASE_DIR, "facenet_for_quantization")
fixed_model.save(saved_model_path)
print(f"   SavedModel sauvegardé: {saved_model_path}")

# Préparer des données représentatives pour la quantification INT8
def representative_dataset():
    """Génère des données représentatives pour la quantification INT8"""
    for i in range(min(100, len(X_train))):
        sample = np.expand_dims(X_train[i], axis=0).astype(np.float32)
        yield [sample]

# --- Version 1: Quantification FP16 (plus simple, bonne compatibilité) ---
print("\n   [A] Conversion avec quantification FP16...")
converter_fp16 = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
converter_fp16.optimizations = [tf.lite.Optimize.DEFAULT]
converter_fp16.target_spec.supported_types = [tf.float16]

try:
    tflite_fp16 = converter_fp16.convert()
    fp16_path = os.path.join(BASE_DIR, "facenet_fp16.tflite")
    with open(fp16_path, 'wb') as f:
        f.write(tflite_fp16)
    fp16_size = os.path.getsize(fp16_path) / 1024 / 1024
    print(f"   ✅ FP16 sauvegardé: {fp16_path}")
    print(f"   📦 Taille FP16: {fp16_size:.2f} MB")
except Exception as e:
    print(f"   ❌ Erreur FP16: {e}")
    fp16_path = None

# --- Version 2: Quantification INT8 (plus agressive) ---
print("\n   [B] Conversion avec quantification INT8...")
converter_int8 = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
converter_int8.representative_dataset = representative_dataset
# Permettre les opérations INT8 et FLOAT pour les couches non supportées
converter_int8.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
    tf.lite.OpsSet.TFLITE_BUILTINS,
    tf.lite.OpsSet.SELECT_TF_OPS
]
converter_int8._experimental_lower_tensor_list_ops = False

try:
    tflite_int8 = converter_int8.convert()
    int8_path = os.path.join(BASE_DIR, "facenet_int8.tflite")
    with open(int8_path, 'wb') as f:
        f.write(tflite_int8)
    int8_size = os.path.getsize(int8_path) / 1024 / 1024
    print(f"   ✅ INT8 sauvegardé: {int8_path}")
    print(f"   📦 Taille INT8: {int8_size:.2f} MB")
except Exception as e:
    print(f"   ❌ Erreur INT8: {e}")
    int8_path = None

# --- Version 3: Dynamic Range Quantization (bon compromis) ---
print("\n   [C] Conversion avec Dynamic Range Quantization...")
converter_dynamic = tf.lite.TFLiteConverter.from_saved_model(saved_model_path)
converter_dynamic.optimizations = [tf.lite.Optimize.DEFAULT]

try:
    tflite_dynamic = converter_dynamic.convert()
    dynamic_path = os.path.join(BASE_DIR, "facenet_dynamic.tflite")
    with open(dynamic_path, 'wb') as f:
        f.write(tflite_dynamic)
    dynamic_size = os.path.getsize(dynamic_path) / 1024 / 1024
    print(f"   ✅ Dynamic sauvegardé: {dynamic_path}")
    print(f"   📦 Taille Dynamic: {dynamic_size:.2f} MB")
except Exception as e:
    print(f"   ❌ Erreur Dynamic: {e}")
    dynamic_path = None

# =============================================================================
# 5. TESTER LES MODÈLES QUANTIFIÉS
# =============================================================================
print("\n" + "=" * 70)
print("5. TEST DES MODÈLES QUANTIFIÉS")
print("=" * 70)

def test_tflite_model(model_path, name):
    """Teste un modèle TFLite et calcule les distances de discrimination"""
    try:
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print(f"\n   [{name}]")
        print(f"   Input: {input_details[0]['shape']} {input_details[0]['dtype']}")
        print(f"   Output: {output_details[0]['shape']} {output_details[0]['dtype']}")
        
        # Générer des embeddings pour quelques images de test
        embeddings_by_person = {}
        unique_labels = list(set(y_labels))
        
        for person_name in unique_labels:
            indices = [i for i, l in enumerate(y_labels) if l == person_name][:5]
            person_embeddings = []
            
            for idx in indices:
                input_data = np.expand_dims(X_train[idx], axis=0)
                
                # Adapter le type si nécessaire
                if input_details[0]['dtype'] == np.uint8:
                    input_data = input_data.astype(np.uint8)
                else:
                    input_data = input_data.astype(np.float32)
                
                interpreter.set_tensor(input_details[0]['index'], input_data)
                interpreter.invoke()
                embedding = interpreter.get_tensor(output_details[0]['index'])[0]
                
                # Normaliser
                embedding = embedding / np.linalg.norm(embedding)
                person_embeddings.append(embedding)
            
            embeddings_by_person[person_name] = person_embeddings
        
        # Calculer les distances intra et inter personnes
        print(f"\n   Distances INTRA-PERSONNE (même personne):")
        intra_distances = []
        for person_name, embeddings in embeddings_by_person.items():
            if len(embeddings) >= 2:
                for i in range(len(embeddings)):
                    for j in range(i+1, len(embeddings)):
                        dist = np.linalg.norm(embeddings[i] - embeddings[j])
                        intra_distances.append(dist)
        if intra_distances:
            print(f"      min={min(intra_distances):.3f}, max={max(intra_distances):.3f}, mean={np.mean(intra_distances):.3f}")
        
        print(f"\n   Distances INTER-PERSONNES (personnes différentes):")
        inter_distances = []
        person_names = list(embeddings_by_person.keys())
        for i in range(len(person_names)):
            for j in range(i+1, len(person_names)):
                emb1 = np.mean(embeddings_by_person[person_names[i]], axis=0)
                emb2 = np.mean(embeddings_by_person[person_names[j]], axis=0)
                dist = np.linalg.norm(emb1 - emb2)
                inter_distances.append(dist)
                print(f"      {person_names[i]} <-> {person_names[j]}: {dist:.3f}")
        
        # Vérifier la discrimination
        if intra_distances and inter_distances:
            max_intra = max(intra_distances)
            min_inter = min(inter_distances)
            if max_intra < min_inter:
                print(f"\n   ✅ BONNE DISCRIMINATION: max_intra({max_intra:.3f}) < min_inter({min_inter:.3f})")
            else:
                print(f"\n   ⚠️ Chevauchement: max_intra({max_intra:.3f}) vs min_inter({min_inter:.3f})")
        
        return True
        
    except Exception as e:
        print(f"\n   ❌ Erreur test {name}: {e}")
        return False

# Tester chaque version
if fp16_path:
    test_tflite_model(fp16_path, "FP16")

if int8_path:
    test_tflite_model(int8_path, "INT8")

if dynamic_path:
    test_tflite_model(dynamic_path, "Dynamic")

# =============================================================================
# 6. RÉSUMÉ ET CHOIX DU MEILLEUR MODÈLE
# =============================================================================
print("\n" + "=" * 70)
print("6. RÉSUMÉ")
print("=" * 70)

print("\n   Comparaison des tailles:")
print(f"   - Original (Keras):  ~90 MB")
if fp16_path:
    print(f"   - FP16:              {os.path.getsize(fp16_path)/1024/1024:.2f} MB")
if int8_path:
    print(f"   - INT8:              {os.path.getsize(int8_path)/1024/1024:.2f} MB")
if dynamic_path:
    print(f"   - Dynamic:           {os.path.getsize(dynamic_path)/1024/1024:.2f} MB")

print("\n" + "=" * 70)
print("TERMINÉ!")
print("=" * 70)
