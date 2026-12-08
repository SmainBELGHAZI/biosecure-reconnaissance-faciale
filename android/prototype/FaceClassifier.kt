package com.example.faceclassifier

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp

/**
 * Résultat de la classification
 */
data class ClassificationResult(
    val label: String,          // "Admis" ou "NonAdmis"
    val confidence: Float,      // Confiance (0-1)
    val logit: Float           // Valeur brute du modèle
)

/**
 * Classe pour classifier les visages avec TensorFlow Lite
 */
class FaceClassifier(private val context: Context) {
    
    private var interpreter: Interpreter? = null
    
    init {
        loadModel()
    }
    
    /**
     * Charge le modèle TFLite depuis les assets
     */
    private fun loadModel() {
        try {
            val modelBuffer = FileUtil.loadMappedFile(context, "face_classifier.tflite")
            interpreter = Interpreter(modelBuffer)
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }
    
    /**
     * Convertit un Bitmap en ByteBuffer normalisé
     * Le modèle attend des valeurs entre 0 et 1 (pixels / 255)
     */
    private fun bitmapToByteBuffer(bitmap: Bitmap): ByteBuffer {
        val byteBuffer = ByteBuffer.allocateDirect(4 * 160 * 160 * 3)
        byteBuffer.order(ByteOrder.nativeOrder())
        
        val pixels = IntArray(160 * 160)
        bitmap.getPixels(pixels, 0, 160, 0, 0, 160, 160)
        
        for (pixel in pixels) {
            // Extraire les canaux RGB et normaliser (÷255)
            val r = ((pixel shr 16) and 0xFF) / 255.0f
            val g = ((pixel shr 8) and 0xFF) / 255.0f
            val b = (pixel and 0xFF) / 255.0f
            
            // Ordre RGB (important!)
            byteBuffer.putFloat(r)
            byteBuffer.putFloat(g)
            byteBuffer.putFloat(b)
        }
        
        return byteBuffer
    }
    
    /**
     * Classifie un visage
     * @param faceBitmap Bitmap du visage (doit être 160x160)
     * @return Résultat de classification ou null en cas d'erreur
     */
    fun classify(faceBitmap: Bitmap): ClassificationResult? {
        if (interpreter == null) {
            return null
        }
        
        try {
            // Vérifier la taille de l'image
            if (faceBitmap.width != 160 || faceBitmap.height != 160) {
                throw Exception("L'image doit être 160x160 pixels, reçu: ${faceBitmap.width}x${faceBitmap.height}")
            }
            
            // Convertir en ByteBuffer normalisé
            val inputBuffer = bitmapToByteBuffer(faceBitmap)
            
            // Préparer l'output
            val output = Array(1) { FloatArray(1) }
            
            // Exécuter la prédiction
            interpreter?.run(inputBuffer, output)
            
            val logit = output[0][0]
            
            // Classification basée sur le logit:
            // logit > 0 → NonAdmis
            // logit < 0 → Admis
            val label = if (logit > 0) "NonAdmis" else "Admis"
            
            // Calculer la probabilité avec fonction sigmoïde
            val probability = 1.0f / (1.0f + exp(-logit))
            
            // Confiance = probabilité de la classe prédite
            val confidence = if (logit > 0) probability else (1 - probability)
            
            return ClassificationResult(label, confidence, logit)
            
        } catch (e: Exception) {
            e.printStackTrace()
            return null
        }
    }
    
    /**
     * Vérifie si le modèle est chargé
     */
    fun isReady(): Boolean {
        return interpreter != null
    }
    
    /**
     * Libère les ressources
     */
    fun close() {
        interpreter?.close()
        interpreter = null
    }
}
