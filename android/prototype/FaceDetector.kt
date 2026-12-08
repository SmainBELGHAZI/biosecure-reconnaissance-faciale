package com.example.faceclassifier

import android.content.Context
import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import org.opencv.objdetect.CascadeClassifier
import java.io.File
import java.io.FileOutputStream

/**
 * Classe pour détecter et extraire les visages des images
 * Utilise OpenCV Haar Cascade (version 4.12.0)
 */
class FaceDetector(private val context: Context) {
    
    private var faceCascade: CascadeClassifier? = null
    
    init {
        loadHaarCascade()
    }
    
    /**
     * Charge le fichier Haar Cascade depuis les assets
     */
    private fun loadHaarCascade() {
        try {
            // Lire le fichier depuis assets
            val inputStream = context.assets.open("haarcascade_frontalface_default.xml")
            val cascadeDir = context.getDir("cascade", Context.MODE_PRIVATE)
            val cascadeFile = File(cascadeDir, "haarcascade_frontalface_default.xml")
            
            // Copier dans un fichier temporaire
            val outputStream = FileOutputStream(cascadeFile)
            val buffer = ByteArray(4096)
            var bytesRead: Int
            while (inputStream.read(buffer).also { bytesRead = it } != -1) {
                outputStream.write(buffer, 0, bytesRead)
            }
            inputStream.close()
            outputStream.close()
            
            // Charger le cascade
            faceCascade = CascadeClassifier(cascadeFile.absolutePath)
            
            if (faceCascade?.empty() == true) {
                faceCascade = null
                throw Exception("Erreur: Impossible de charger le Haar Cascade")
            }
            
            // Nettoyer le fichier temporaire
            cascadeFile.delete()
            
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }
    
    /**
     * Extrait le visage d'un Bitmap
     * @param bitmap Image d'entrée
     * @return Bitmap du visage (160x160) ou null si aucun visage détecté
     */
    fun extractFace(bitmap: Bitmap): Bitmap? {
        if (faceCascade == null) {
            return null
        }
        
        try {
            // Convertir Bitmap en Mat OpenCV
            val mat = Mat()
            Utils.bitmapToMat(bitmap, mat)
            
            // Convertir en niveaux de gris pour la détection
            val grayMat = Mat()
            Imgproc.cvtColor(mat, grayMat, Imgproc.COLOR_RGB2GRAY)
            
            // Détecter les visages
            val faces = MatOfRect()
            faceCascade?.detectMultiScale(
                grayMat,
                faces,
                1.1,        // scaleFactor
                5,          // minNeighbors
                0,          // flags
                Size(30.0, 30.0),  // minSize
                Size()      // maxSize
            )
            
            val facesArray = faces.toArray()
            if (facesArray.isEmpty()) {
                return null
            }
            
            // Prendre le visage le plus grand (probablement le principal)
            val largestFace = facesArray.maxByOrNull { it.width * it.height } ?: return null
            
            // Ajouter une marge de 20% autour du visage
            val marginX = (largestFace.width * 0.2).toInt()
            val marginY = (largestFace.height * 0.2).toInt()
            
            val x1 = maxOf(0, largestFace.x - marginX)
            val y1 = maxOf(0, largestFace.y - marginY)
            val x2 = minOf(mat.cols(), largestFace.x + largestFace.width + marginX)
            val y2 = minOf(mat.rows(), largestFace.y + largestFace.height + marginY)
            
            // Extraire le visage
            val faceRect = Rect(x1, y1, x2 - x1, y2 - y1)
            val faceMat = Mat(mat, faceRect)
            
            // Redimensionner à 160x160 (taille requise par le modèle)
            val resizedFace = Mat()
            Imgproc.resize(faceMat, resizedFace, Size(160.0, 160.0))
            
            // Convertir en Bitmap
            val faceBitmap = Bitmap.createBitmap(
                resizedFace.cols(),
                resizedFace.rows(),
                Bitmap.Config.ARGB_8888
            )
            Utils.matToBitmap(resizedFace, faceBitmap)
            
            // Libérer la mémoire
            mat.release()
            grayMat.release()
            faceMat.release()
            resizedFace.release()
            
            return faceBitmap
            
        } catch (e: Exception) {
            e.printStackTrace()
            return null
        }
    }
    
    /**
     * Vérifie si le détecteur est prêt
     */
    fun isReady(): Boolean {
        return faceCascade != null
    }
}
