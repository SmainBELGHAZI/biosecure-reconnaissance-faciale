package com.example.admisclassifier

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.util.Log
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import org.opencv.android.OpenCVLoader
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import org.opencv.objdetect.CascadeClassifier
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

class MainActivity : ComponentActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var captureButton: Button
    private lateinit var resultText: TextView
    private lateinit var imageView: ImageView
    private lateinit var interpreter: Interpreter
    private lateinit var faceCascade: CascadeClassifier

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            startCamera()
        } else {
            Toast.makeText(this, "Permission caméra refusée", Toast.LENGTH_SHORT).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        captureButton = findViewById(R.id.captureButton)
        resultText = findViewById(R.id.resultText)
        imageView = findViewById(R.id.imageView)

        // Initialiser OpenCV
        if (!OpenCVLoader.initDebug()) {
            Toast.makeText(this, "❌ OpenCV non initialisé", Toast.LENGTH_SHORT).show()
            return
        }

        // Charger Haar Cascade
        try {
            val cascadeFile = loadCascadeFile()
            faceCascade = CascadeClassifier(cascadeFile.absolutePath)
            if (faceCascade.empty()) {
                Toast.makeText(this, "❌ Haar Cascade vide", Toast.LENGTH_SHORT).show()
                return
            }
            Toast.makeText(this, "✅ Haar Cascade chargé", Toast.LENGTH_SHORT).show()
        } catch (e: Exception) {
            Toast.makeText(this, "❌ Erreur Cascade: ${e.message}", Toast.LENGTH_LONG).show()
            e.printStackTrace()
            return
        }

        // Charger le modèle TFLite
        try {
            interpreter = Interpreter(loadModelFile())
            Toast.makeText(this, "✅ Modèle chargé", Toast.LENGTH_SHORT).show()
        } catch (e: Exception) {
            Toast.makeText(this, "❌ Erreur modèle: ${e.message}", Toast.LENGTH_LONG).show()
            e.printStackTrace()
            return
        }

        // Demander permission caméra
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        captureButton.setOnClickListener {
            captureAndClassify()
        }
    }

    private fun loadCascadeFile(): File {
        val cascadeFile = File(getExternalFilesDir(null), "haarcascade_frontalface_default.xml")
        
        try {
            // Toujours recopier pour s'assurer que le fichier est à jour
            val inputStream = assets.open("haarcascade_frontalface_default.xml")
            val outputStream = FileOutputStream(cascadeFile)
            
            inputStream.copyTo(outputStream)
            
            outputStream.flush()
            outputStream.close()
            inputStream.close()
            
            Log.d("CascadeLoader", "Fichier copié vers: ${cascadeFile.absolutePath}")
            
            if (!cascadeFile.exists()) {
                throw Exception("Le fichier n'a pas été créé")
            }
            
            if (cascadeFile.length() == 0L) {
                throw Exception("Le fichier est vide")
            }
            
            Log.d("CascadeLoader", "Taille du fichier: ${cascadeFile.length()} bytes")
            
        } catch (e: Exception) {
            Log.e("CascadeLoader", "Erreur lors de la copie: ${e.message}")
            throw e
        }
        
        return cascadeFile
    }

    private fun loadModelFile(): MappedByteBuffer {
        val fileDescriptor = assets.openFd("admis_classifier_compatible.tflite")
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }

            val cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA  // Utiliser caméra arrière (seule disponible sur émulateur)

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, cameraSelector, preview)
            } catch (e: Exception) {
                e.printStackTrace()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun extractFace(bitmap: Bitmap): Bitmap? {
        // Convertir Bitmap en Mat OpenCV
        val mat = Mat()
        Utils.bitmapToMat(bitmap, mat)

        // Convertir en niveaux de gris
        val gray = Mat()
        Imgproc.cvtColor(mat, gray, Imgproc.COLOR_BGR2GRAY)

        // Détecter les visages
        val faces = MatOfRect()
        faceCascade.detectMultiScale(
            gray,
            faces,
            1.1,        // scaleFactor (IDENTIQUE à Python)
            5,          // minNeighbors (IDENTIQUE à Python)
            0,
            Size(30.0, 30.0),
            Size()
        )

        if (faces.toArray().isEmpty()) {
            Log.d("FaceDetection", "Aucun visage détecté")
            return null
        }

        // Prendre le plus grand visage
        val largestFace = faces.toArray().maxByOrNull { it.width * it.height } ?: return null
        Log.d("FaceDetection", "Visage détecté: ${largestFace.width}x${largestFace.height}")

        // Ajouter une marge de 20% (IDENTIQUE à Python)
        val marginX = (largestFace.width * 0.2).toInt()
        val marginY = (largestFace.height * 0.2).toInt()

        val x1 = max(0, largestFace.x - marginX)
        val y1 = max(0, largestFace.y - marginY)
        val x2 = min(mat.cols(), largestFace.x + largestFace.width + marginX)
        val y2 = min(mat.rows(), largestFace.y + largestFace.height + marginY)

        // Extraire le visage
        val faceROI = mat.submat(y1, y2, x1, x2)

        // Redimensionner à 160x160
        val resized = Mat()
        Imgproc.resize(faceROI, resized, Size(160.0, 160.0))

        // Convertir en Bitmap
        val faceBitmap = Bitmap.createBitmap(160, 160, Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(resized, faceBitmap)

        // Nettoyer
        mat.release()
        gray.release()
        faceROI.release()
        resized.release()

        return faceBitmap
    }

    private fun captureAndClassify() {
        val bitmap = previewView.bitmap ?: return

        // 🔥 CRITIQUE : EXTRAIRE LE VISAGE D'ABORD !
        val faceBitmap = extractFace(bitmap)

        if (faceBitmap == null) {
            resultText.text = "❌ Aucun visage détecté"
            resultText.setTextColor(getColor(android.R.color.holo_red_dark))
            imageView.setImageBitmap(bitmap)
            return
        }

        // Afficher le visage extrait
        imageView.setImageBitmap(faceBitmap)

        // Prétraiter l'image
        val input = preprocessImage(faceBitmap)

        // Prédiction
        val output = Array(1) { FloatArray(1) }
        interpreter.run(input, output)

        // Interpréter
        val logit = output[0][0]
        Log.d("Prediction", "Logit: $logit")

        // 🔥 CRITIQUE : Comparer le LOGIT, pas la probabilité !
        val probability = sigmoid(logit)
        val confidence = if (logit > 0) probability else (1 - probability)

        // 🛡️ SÉCURITÉ : Rejeter les prédictions avec confiance < 60%
        val CONFIDENCE_THRESHOLD = 0.60f
        
        val result: String
        val displayColor: Int
        
        if (confidence < CONFIDENCE_THRESHOLD) {
            // Confiance trop faible = personne inconnue = refuser l'accès
            result = "NonAdmis"
            displayColor = getColor(android.R.color.holo_red_dark)
            resultText.text = "⚠️ Visage inconnu\nAccès refusé\nConfiance: ${(confidence * 100).toInt()}%"
            Log.d("Prediction", "Confiance trop faible (${confidence * 100}%) - Rejeté comme NonAdmis")
        } else {
            // Confiance suffisante = utiliser la prédiction du modèle
            result = if (logit > 0) "NonAdmis" else "Admis"
            displayColor = if (result == "Admis")
                getColor(android.R.color.holo_green_dark)
            else
                getColor(android.R.color.holo_red_dark)
            
            resultText.text = "Résultat: $result\nConfiance: ${(confidence * 100).toInt()}%"
            Log.d("Prediction", "Résultat: $result, Confiance: ${confidence * 100}%")
        }

        resultText.setTextColor(displayColor)
    }

    private fun preprocessImage(bitmap: Bitmap): ByteBuffer {
        val inputSize = 160
        val byteBuffer = ByteBuffer.allocateDirect(4 * inputSize * inputSize * 3)
        byteBuffer.order(ByteOrder.nativeOrder())

        val intValues = IntArray(inputSize * inputSize)
        bitmap.getPixels(intValues, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)

        var pixel = 0
        for (i in 0 until inputSize) {
            for (j in 0 until inputSize) {
                val value = intValues[pixel++]
                // Normaliser (0-255 -> 0-1) ✅ CORRECT
                byteBuffer.putFloat(((value shr 16) and 0xFF) / 255.0f)  // R
                byteBuffer.putFloat(((value shr 8) and 0xFF) / 255.0f)   // G
                byteBuffer.putFloat((value and 0xFF) / 255.0f)           // B
            }
        }
        return byteBuffer
    }

    private fun sigmoid(x: Float): Float {
        return (1.0 / (1.0 + exp(-x.toDouble()))).toFloat()
    }

    override fun onDestroy() {
        super.onDestroy()
        interpreter.close()
    }
}
