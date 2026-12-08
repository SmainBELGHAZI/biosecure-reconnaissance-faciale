
import cv2
import numpy as np
import tensorflow as tf

# 1. CHARGER le détecteur de visages Haar Cascade
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# 2. CHARGER le modèle TFLite équilibré
interpreter = tf.lite.Interpreter(model_path='admis_classifier_balanced.tflite')
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def extract_face(image, target_size=(160, 160)):
    """
    CRITIQUE: Cette fonction doit être identique à celle de l'entraînement !
    """
    # Convertir en niveaux de gris
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Détecter les visages
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    
    if len(faces) == 0:
        return None
    
    # Prendre le plus grand visage
    face = max(faces, key=lambda rect: rect[2] * rect[3])
    x, y, w, h = face
    
    # Ajouter une marge de 20%
    img_h, img_w = image.shape[:2]
    margin_x = int(w * 0.2)
    margin_y = int(h * 0.2)
    
    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)
    x2 = min(img_w, x + w + margin_x)
    y2 = min(img_h, y + h + margin_y)
    
    # Extraire et redimensionner
    face_img = image[y1:y2, x1:x2]
    face_resized = cv2.resize(face_img, target_size)
    
    return face_resized

def predict(image):
    """
    Faire une prédiction sur une image capturée
    """
    # ÉTAPE 1: Extraire le visage (CRUCIAL !)
    face = extract_face(image)
    
    if face is None:
        return None, "Aucun visage détecté"
    
    # ÉTAPE 2: Normaliser (diviser par 255.0)
    face_normalized = face.astype(np.float32) / 255.0
    
    # ÉTAPE 3: Ajouter dimension batch
    face_batch = np.expand_dims(face_normalized, axis=0)
    
    # ÉTAPE 4: Prédire avec TFLite
    interpreter.set_tensor(input_details[0]['index'], face_batch)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    
    # ÉTAPE 5: Interpréter le résultat
    logit = output[0][0]
    probability = 1 / (1 + np.exp(-logit))  # sigmoid
    
    # ÉTAPE 6: Classifier (logit < 0 = Admis, logit > 0 = NonAdmis)
    if logit < 0:
        result = "Admis"
        confidence = 1 - probability
    else:
        result = "NonAdmis"
        confidence = probability
    
    return result, confidence * 100

# Utilisation dans l'app:
# image = cv2.imread("captured_photo.jpg")  # ou depuis la caméra
# result, confidence = predict(image)
# print(f"{result} - Confiance: {confidence:.0f}%")
