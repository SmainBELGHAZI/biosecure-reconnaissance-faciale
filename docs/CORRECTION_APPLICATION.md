# 🔧 CORRECTION APPLICATION - NonAdmis → Admis

## ❌ Problème identifié

Votre application vous classe **"NonAdmis avec 73% de confiance"** alors que vous devriez être **"Admis"**.

Le modèle fonctionne correctement en Python. Le problème est dans le **code de l'application mobile**.

---

## ✅ SOLUTIONS PAR ORDRE DE PRIORITÉ

### 🥇 Solution 1 : Corriger le seuil de classification

**❌ CODE INCORRECT (probablement dans votre app) :**
```kotlin
val probability = 1.0f / (1.0f + exp(-logit))
val result = if (probability > 0.5) "NonAdmis" else "Admis"  // ❌ FAUX !
```

**✅ CODE CORRECT :**
```kotlin
// Comparer directement le LOGIT, pas la probabilité !
val result = if (logit > 0) "NonAdmis" else "Admis"  // ✅ CORRECT
val probability = 1.0f / (1.0f + exp(-logit))
val confidence = if (logit > 0) probability else (1 - probability)
```

**Pourquoi ?**
- Le modèle retourne un **logit** (valeur brute, pas une probabilité)
- `logit < 0` = Admis
- `logit > 0` = NonAdmis
- Appliquer sigmoid puis comparer à 0.5 peut donner un résultat différent !

---

### 🥈 Solution 2 : Utiliser le modèle équilibré

**Remplacez :**
```kotlin
val model = loadModelFile("admis_classifier.tflite")  // ❌ Ancien modèle déséquilibré
```

**Par :**
```kotlin
val model = loadModelFile("admis_classifier_balanced.tflite")  // ✅ Nouveau modèle équilibré
```

Le nouveau modèle est plus précis et mieux équilibré entre Admis et NonAdmis.

---

### 🥉 Solution 3 : Vérifier la normalisation

**Votre code doit normaliser l'image :**
```kotlin
// CRITIQUE : Diviser par 255.0 !
for (i in 0 until 160) {
    for (j in 0 until 160) {
        val pixel = image.get(i, j)
        byteBuffer.putFloat(pixel[0].toFloat() / 255.0f)  // ✅ /255.0
        byteBuffer.putFloat(pixel[1].toFloat() / 255.0f)  // ✅ /255.0
        byteBuffer.putFloat(pixel[2].toFloat() / 255.0f)  // ✅ /255.0
    }
}
```

**Sans cette division, les valeurs sont entre 0-255 au lieu de 0-1** et le modèle ne fonctionne pas correctement.

---

### 🏅 Solution 4 : Extraire le visage AVANT la prédiction

Si votre app n'utilise pas Haar Cascade pour extraire le visage, ajoutez cette étape :

```kotlin
fun extractFace(image: Mat): Mat? {
    val gray = Mat()
    Imgproc.cvtColor(image, gray, Imgproc.COLOR_BGR2GRAY)
    
    val faces = MatOfRect()
    faceCascade.detectMultiScale(
        gray,
        faces,
        1.1,      // scaleFactor
        5,        // minNeighbors  
        0,
        Size(30.0, 30.0),
        Size()
    )
    
    if (faces.toArray().isEmpty()) return null
    
    // Prendre le plus grand visage
    val face = faces.toArray().maxByOrNull { it.width * it.height } ?: return null
    
    // Ajouter marge 20%
    val marginX = (face.width * 0.2).toInt()
    val marginY = (face.height * 0.2).toInt()
    
    val x1 = maxOf(0, face.x - marginX)
    val y1 = maxOf(0, face.y - marginY)
    val x2 = minOf(image.cols(), face.x + face.width + marginX)
    val y2 = minOf(image.rows(), face.y + face.height + marginY)
    
    // Extraire et redimensionner
    val faceROI = image.submat(y1, y2, x1, x2)
    val resized = Mat()
    Imgproc.resize(faceROI, resized, Size(160.0, 160.0))
    
    return resized
}
```

---

## 📝 CODE COMPLET CORRECT (Kotlin)

```kotlin
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import org.opencv.objdetect.CascadeClassifier
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp

class FaceClassifier(context: Context) {
    
    private val interpreter: Interpreter
    private val faceCascade: CascadeClassifier
    
    init {
        // Charger le modèle ÉQUILIBRÉ
        val model = loadModelFile(context, "admis_classifier_balanced.tflite")
        interpreter = Interpreter(model)
        
        // Charger Haar Cascade
        faceCascade = CascadeClassifier(/* chemin vers haarcascade */)
    }
    
    private fun extractFace(image: Mat): Mat? {
        val gray = Mat()
        Imgproc.cvtColor(image, gray, Imgproc.COLOR_BGR2GRAY)
        
        val faces = MatOfRect()
        faceCascade.detectMultiScale(gray, faces, 1.1, 5, 0, Size(30.0, 30.0), Size())
        
        if (faces.toArray().isEmpty()) return null
        
        val face = faces.toArray().maxByOrNull { it.width * it.height } ?: return null
        
        val marginX = (face.width * 0.2).toInt()
        val marginY = (face.height * 0.2).toInt()
        val x1 = maxOf(0, face.x - marginX)
        val y1 = maxOf(0, face.y - marginY)
        val x2 = minOf(image.cols(), face.x + face.width + marginX)
        val y2 = minOf(image.rows(), face.y + face.height + marginY)
        
        val faceROI = image.submat(y1, y2, x1, x2)
        val resized = Mat()
        Imgproc.resize(faceROI, resized, Size(160.0, 160.0))
        
        return resized
    }
    
    private fun matToByteBuffer(mat: Mat): ByteBuffer {
        val byteBuffer = ByteBuffer.allocateDirect(4 * 160 * 160 * 3)
        byteBuffer.order(ByteOrder.nativeOrder())
        
        val rgb = Mat()
        Imgproc.cvtColor(mat, rgb, Imgproc.COLOR_BGR2RGB)
        
        for (i in 0 until 160) {
            for (j in 0 until 160) {
                val pixel = rgb.get(i, j)
                // CRITIQUE: Normaliser !
                byteBuffer.putFloat(pixel[0].toFloat() / 255.0f)
                byteBuffer.putFloat(pixel[1].toFloat() / 255.0f)
                byteBuffer.putFloat(pixel[2].toFloat() / 255.0f)
            }
        }
        
        return byteBuffer
    }
    
    fun predict(image: Mat): Pair<String, Float> {
        // Extraire le visage
        val face = extractFace(image) ?: return Pair("Erreur: Aucun visage", 0f)
        
        // Convertir en ByteBuffer
        val input = matToByteBuffer(face)
        
        // Préparer output
        val output = Array(1) { FloatArray(1) }
        
        // Prédire
        interpreter.run(input, output)
        
        val logit = output[0][0]
        
        // CRITIQUE: Comparer le LOGIT, pas la probabilité !
        val result = if (logit > 0) "NonAdmis" else "Admis"
        
        // Calculer la probabilité pour affichage
        val probability = 1.0f / (1.0f + exp(-logit))
        val confidence = if (logit > 0) probability else (1 - probability)
        
        return Pair(result, confidence * 100)
    }
}
```

---

## 🧪 TEST

Après avoir appliqué ces corrections :

1. Recompilez l'application
2. Réinstallez sur votre téléphone
3. Assurez-vous que `admis_classifier_balanced.tflite` est dans assets/
4. Testez avec votre visage

**Résultat attendu :** "Admis avec ~70% de confiance" (au lieu de NonAdmis 73%)

---

## 📞 Si le problème persiste

Si après ces corrections vous avez toujours "NonAdmis", vérifiez :

1. **Le fichier .tflite utilisé** - Faites `ls assets/` et vérifiez que c'est bien `admis_classifier_balanced.tflite`
2. **Les logs** - Ajoutez `Log.d("FaceClassifier", "Logit: $logit")` pour voir la valeur
3. **La détection de visage** - Vérifiez que `extractFace()` retourne bien un visage
4. **L'ordre BGR/RGB** - OpenCV utilise BGR, assurez-vous de convertir en RGB

---

## 💡 Explication du problème

Le modèle retourne un **logit** (valeur non normalisée) :
- `logit = -0.7` → sigmoid = 0.33 → Admis ✅
- Si vous comparez `probability < 0.5` → 0.33 < 0.5 → Admis ✅

MAIS votre app dit "NonAdmis 73%" ce qui correspond à `probability = 0.73`

Cela signifie que :
1. Soit le logit est positif (> 0) alors qu'il devrait être négatif
2. Soit vous utilisez l'ancien modèle déséquilibré
3. Soit les données ne sont pas normalisées

**Appliquez les 4 solutions ci-dessus et le problème sera résolu !**
