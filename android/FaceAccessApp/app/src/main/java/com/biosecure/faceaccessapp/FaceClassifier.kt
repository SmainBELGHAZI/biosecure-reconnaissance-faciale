package com.biosecure.faceaccessapp

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Classificateur de visages utilisant TensorFlow Lite
 * Modèle entraîné pour classification binaire: Admis vs NonAdmis
 * 
 * Le modèle produit des logits (valeurs brutes):
 * - output < seuil : Admis (classe 0)
 * - output >= seuil : NonAdmis (classe 1)
 * 
 * Statistiques du modèle:
 * - Admis: outputs entre -2.5 et +2.5, moyenne ~0.1
 * - NonAdmis: outputs entre 0.2 et 2.0, moyenne ~1.0
 */
class FaceClassifier(private val context: Context) {
    
    private var interpreter: Interpreter? = null
    
    // Paramètres du modèle
    private val inputSize = 160
    private val pixelSize = 3 // RGB
    private val modelFileName = "face_classifier.tflite"
    
    // Seuil pour la classification (logit)
    // Le modèle produit des logits: Admis ~0, NonAdmis ~1
    // Seuil de 0.5 pour séparer les deux classes
    private val admisThreshold = 0.5f  // output < 0.5 = Admis
    
    companion object {
        private const val TAG = "FaceClassifier"
    }
    
    init {
        loadModel()
    }
    
    private fun loadModel() {
        try {
            val modelBuffer = loadModelFile()
            
            val options = Interpreter.Options().apply {
                setNumThreads(4)
            }
            
            interpreter = Interpreter(modelBuffer, options)
            
            Log.d(TAG, "Modèle TFLite chargé avec succès")
            
            val inputTensor = interpreter?.getInputTensor(0)
            val outputTensor = interpreter?.getOutputTensor(0)
            Log.d(TAG, "Input shape: ${inputTensor?.shape()?.contentToString()}")
            Log.d(TAG, "Output shape: ${outputTensor?.shape()?.contentToString()}")
            
        } catch (e: Exception) {
            Log.e(TAG, "Erreur chargement modèle: ${e.message}", e)
            throw RuntimeException("Impossible de charger le modèle TFLite", e)
        }
    }
    
    private fun loadModelFile(): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(modelFileName)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }
    
    /**
     * Classifie un visage
     */
    fun classify(faceBitmap: Bitmap): ClassificationResult {
        val interpreter = this.interpreter 
            ?: throw IllegalStateException("Modèle non initialisé")
        
        // Redimensionner l'image à 160x160
        val resizedBitmap = Bitmap.createScaledBitmap(faceBitmap, inputSize, inputSize, true)
        
        // Convertir en ByteBuffer
        val inputBuffer = convertBitmapToByteBuffer(resizedBitmap)
        
        // Buffer de sortie (1 valeur sigmoid)
        val outputArray = Array(1) { FloatArray(1) }
        
        // Exécuter l'inférence
        interpreter.run(inputBuffer, outputArray)
        
        val output = outputArray[0][0]
        
        // Classification:
        // output < admisThreshold = Admis
        // output >= admisThreshold = NonAdmis
        val isAdmis = output < admisThreshold
        val label = if (isAdmis) "Admis" else "NonAdmis"
        
        // Calcul de la confiance basé sur la distance au seuil
        // Appliquer sigmoid pour normaliser entre 0 et 1
        val sigmoid = 1.0f / (1.0f + kotlin.math.exp(-output))
        val confidence = if (isAdmis) {
            1.0f - sigmoid  // Plus l'output est négatif, plus on est confiant qu'il est Admis
        } else {
            sigmoid  // Plus l'output est positif, plus on est confiant qu'il est NonAdmis
        }
        
        Log.d(TAG, "Classification: label=$label, output=$output, confidence=$confidence")
        
        return ClassificationResult(
            label = label,
            confidence = confidence,
            logit = output
        )
    }
    
    private fun convertBitmapToByteBuffer(bitmap: Bitmap): ByteBuffer {
        val byteBuffer = ByteBuffer.allocateDirect(4 * inputSize * inputSize * pixelSize)
        byteBuffer.order(ByteOrder.nativeOrder())
        
        val intValues = IntArray(inputSize * inputSize)
        bitmap.getPixels(intValues, 0, inputSize, 0, 0, inputSize, inputSize)
        
        for (pixelValue in intValues) {
            val r = (pixelValue shr 16 and 0xFF) / 255.0f
            val g = (pixelValue shr 8 and 0xFF) / 255.0f
            val b = (pixelValue and 0xFF) / 255.0f
            
            byteBuffer.putFloat(r)
            byteBuffer.putFloat(g)
            byteBuffer.putFloat(b)
        }
        
        return byteBuffer
    }
    
    fun close() {
        interpreter?.close()
        interpreter = null
        Log.d(TAG, "Ressources libérées")
    }
    
    data class ClassificationResult(
        val label: String,
        val confidence: Float,
        val logit: Float
    )
}
