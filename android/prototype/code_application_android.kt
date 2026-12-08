
// MainActivity.kt ou MainActivity.java

import org.opencv.android.CameraBridgeViewBase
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
        // Charger le modèle TFLite équilibré
        val model = loadModelFile(context, "admis_classifier_balanced.tflite")
        interpreter = Interpreter(model)
        
        // Charger Haar Cascade
        val cascadeFile = File(context.cacheDir, "haarcascade_frontalface_default.xml")
        // ... copier le fichier cascade depuis assets ...
        faceCascade = CascadeClassifier(cascadeFile.absolutePath)
    }
    
    // ÉTAPE 1: Extraire le visage (IDENTIQUE à Python)
    private fun extractFace(image: Mat): Mat? {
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
        
        if (faces.toArray().isEmpty()) {
            return null
        }
        
        // Prendre le plus grand visage
        val largestFace = faces.toArray().maxByOrNull { it.width * it.height } ?: return null
        
        // Ajouter marge de 20%
        val marginX = (largestFace.width * 0.2).toInt()
        val marginY = (largestFace.height * 0.2).toInt()
        
        val x1 = maxOf(0, largestFace.x - marginX)
        val y1 = maxOf(0, largestFace.y - marginY)
        val x2 = minOf(image.cols(), largestFace.x + largestFace.width + marginX)
        val y2 = minOf(image.rows(), largestFace.y + largestFace.height + marginY)
        
        // Extraire et redimensionner à 160x160
        val faceROI = image.submat(y1, y2, x1, x2)
        val resized = Mat()
        Imgproc.resize(faceROI, resized, Size(160.0, 160.0))
        
        return resized
    }
    
    // ÉTAPE 2: Convertir Mat en ByteBuffer normalisé
    private fun matToByteBuffer(mat: Mat): ByteBuffer {
        val byteBuffer = ByteBuffer.allocateDirect(4 * 160 * 160 * 3)
        byteBuffer.order(ByteOrder.nativeOrder())
        
        val pixels = IntArray(160 * 160)
        // OpenCV utilise BGR, on doit convertir en RGB
        val rgb = Mat()
        Imgproc.cvtColor(mat, rgb, Imgproc.COLOR_BGR2RGB)
        
        for (i in 0 until 160) {
            for (j in 0 until 160) {
                val pixel = rgb.get(i, j)
                // Normaliser: diviser par 255.0
                byteBuffer.putFloat(pixel[0].toFloat() / 255.0f)  // R
                byteBuffer.putFloat(pixel[1].toFloat() / 255.0f)  // G
                byteBuffer.putFloat(pixel[2].toFloat() / 255.0f)  // B
            }
        }
        
        return byteBuffer
    }
    
    // ÉTAPE 3: Faire la prédiction
    fun predict(image: Mat): Pair<String, Float> {
        // Extraire le visage
        val face = extractFace(image) ?: return Pair("Erreur", 0f)
        
        // Préparer l'input
        val input = matToByteBuffer(face)
        
        // Préparer l'output
        val output = Array(1) { FloatArray(1) }
        
        // Prédire
        interpreter.run(input, output)
        
        val logit = output[0][0]
        val probability = 1.0f / (1.0f + exp(-logit))
        
        // Classifier: logit < 0 = Admis
        val result = if (logit < 0) "Admis" else "NonAdmis"
        val confidence = if (logit < 0) (1 - probability) else probability
        
        return Pair(result, confidence * 100)
    }
}

// Utilisation dans l'Activity:
// val classifier = FaceClassifier(this)
// val (result, confidence) = classifier.predict(capturedImage)
// textView.text = "$result - ${confidence.toInt()}%"
