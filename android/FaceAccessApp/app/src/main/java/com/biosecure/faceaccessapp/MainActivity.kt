package com.biosecure.faceaccessapp

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import com.biosecure.faceaccessapp.databinding.ActivityMainBinding
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    
    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var faceClassifier: FaceClassifier
    private lateinit var faceDetector: FaceDetector
    
    private var imageCapture: ImageCapture? = null
    private var isProcessing = false
    
    companion object {
        private const val TAG = "FaceAccessApp"
    }
    
    // Permission launcher
    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (isGranted) {
            startCamera()
        } else {
            Toast.makeText(this, "Permission caméra requise", Toast.LENGTH_LONG).show()
        }
    }
    
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        
        // Initialiser le classificateur TFLite
        faceClassifier = FaceClassifier(this)
        
        // Initialiser le détecteur de visages ML Kit
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(0.15f)
            .build()
        faceDetector = FaceDetection.getClient(options)
        
        // Executor pour la caméra
        cameraExecutor = Executors.newSingleThreadExecutor()
        
        // Vérifier les permissions
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
        
        // Bouton de capture
        binding.btnCapture.setOnClickListener {
            if (!isProcessing) {
                captureAndAnalyze()
            }
        }
    }
    
    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            
            // Preview
            val preview = Preview.Builder()
                .build()
                .also {
                    it.setSurfaceProvider(binding.previewView.surfaceProvider)
                }
            
            // ImageCapture
            imageCapture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()
            
            // Sélectionner la caméra frontale
            val cameraSelector = CameraSelector.DEFAULT_FRONT_CAMERA
            
            try {
                // Unbind avant de rebind
                cameraProvider.unbindAll()
                
                // Bind les use cases
                cameraProvider.bindToLifecycle(
                    this,
                    cameraSelector,
                    preview,
                    imageCapture
                )
                
                Log.d(TAG, "Caméra démarrée avec succès")
                
            } catch (exc: Exception) {
                Log.e(TAG, "Erreur démarrage caméra", exc)
                Toast.makeText(this, "Erreur caméra: ${exc.message}", Toast.LENGTH_SHORT).show()
            }
            
        }, ContextCompat.getMainExecutor(this))
    }
    
    private fun captureAndAnalyze() {
        val imageCapture = imageCapture ?: return
        
        isProcessing = true
        updateUI(processing = true)
        
        imageCapture.takePicture(
            ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageCapturedCallback() {
                
                override fun onCaptureSuccess(imageProxy: ImageProxy) {
                    val bitmap = imageProxyToBitmap(imageProxy)
                    imageProxy.close()
                    
                    if (bitmap != null) {
                        detectAndClassifyFace(bitmap)
                    } else {
                        showResult(false, "Erreur de capture", null)
                        isProcessing = false
                        updateUI(processing = false)
                    }
                }
                
                override fun onError(exception: ImageCaptureException) {
                    Log.e(TAG, "Erreur capture: ${exception.message}")
                    showResult(false, "Erreur de capture", null)
                    isProcessing = false
                    updateUI(processing = false)
                }
            }
        )
    }
    
    private fun imageProxyToBitmap(imageProxy: ImageProxy): Bitmap? {
        val planeProxy = imageProxy.planes[0]
        val buffer = planeProxy.buffer
        val bytes = ByteArray(buffer.remaining())
        buffer.get(bytes)
        
        return try {
            val bitmap = android.graphics.BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
            
            // Rotation si nécessaire
            val rotation = imageProxy.imageInfo.rotationDegrees
            if (rotation != 0) {
                val matrix = Matrix()
                matrix.postRotate(rotation.toFloat())
                // Mirror pour caméra frontale
                matrix.postScale(-1f, 1f)
                Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
            } else {
                bitmap
            }
        } catch (e: Exception) {
            Log.e(TAG, "Erreur conversion bitmap", e)
            null
        }
    }
    
    private fun detectAndClassifyFace(bitmap: Bitmap) {
        val inputImage = InputImage.fromBitmap(bitmap, 0)
        
        faceDetector.process(inputImage)
            .addOnSuccessListener { faces ->
                if (faces.isEmpty()) {
                    showResult(false, "Aucun visage détecté", null)
                    isProcessing = false
                    updateUI(processing = false)
                    return@addOnSuccessListener
                }
                
                // Prendre le plus grand visage
                val face = faces.maxByOrNull { 
                    it.boundingBox.width() * it.boundingBox.height() 
                }
                
                if (face != null) {
                    classifyFace(bitmap, face)
                } else {
                    showResult(false, "Visage invalide", null)
                    isProcessing = false
                    updateUI(processing = false)
                }
            }
            .addOnFailureListener { e ->
                Log.e(TAG, "Erreur détection visage", e)
                showResult(false, "Erreur détection", null)
                isProcessing = false
                updateUI(processing = false)
            }
    }
    
    private fun classifyFace(bitmap: Bitmap, face: Face) {
        try {
            // Extraire la région du visage avec marge
            val boundingBox = face.boundingBox
            
            // Ajouter 20% de marge
            val marginX = (boundingBox.width() * 0.2f).toInt()
            val marginY = (boundingBox.height() * 0.2f).toInt()
            
            val left = maxOf(0, boundingBox.left - marginX)
            val top = maxOf(0, boundingBox.top - marginY)
            val right = minOf(bitmap.width, boundingBox.right + marginX)
            val bottom = minOf(bitmap.height, boundingBox.bottom + marginY)
            
            val width = right - left
            val height = bottom - top
            
            if (width <= 0 || height <= 0) {
                showResult(false, "Visage trop petit", null)
                isProcessing = false
                updateUI(processing = false)
                return
            }
            
            // Extraire le visage
            val faceBitmap = Bitmap.createBitmap(bitmap, left, top, width, height)
            
            // Classifier avec TFLite
            val result = faceClassifier.classify(faceBitmap)
            
            // Afficher le résultat avec la photo
            val isAdmis = result.label == "Admis"
            val message = if (isAdmis) {
                "✅ ACCÈS AUTORISÉ\nConfiance: ${(result.confidence * 100).toInt()}%"
            } else {
                "❌ ACCÈS REFUSÉ\nPersonne non autorisée"
            }
            
            showResult(isAdmis, message, faceBitmap)
            
        } catch (e: Exception) {
            Log.e(TAG, "Erreur classification", e)
            showResult(false, "Erreur classification", null)
        } finally {
            isProcessing = false
            updateUI(processing = false)
        }
    }
    
    private fun showResult(isAdmis: Boolean, message: String, faceBitmap: Bitmap?) {
        runOnUiThread {
            binding.tvResult.text = message
            
            // Afficher la photo capturée
            if (faceBitmap != null) {
                binding.ivCapturedFace.setImageBitmap(faceBitmap)
                binding.cardCapturedFace.visibility = android.view.View.VISIBLE
            } else {
                binding.cardCapturedFace.visibility = android.view.View.GONE
            }
            
            // Couleur selon le résultat
            val color = if (isAdmis) {
                ContextCompat.getColor(this, R.color.access_granted)
            } else {
                ContextCompat.getColor(this, R.color.access_denied)
            }
            binding.tvResult.setTextColor(color)
            binding.cardResult.setCardBackgroundColor(
                if (isAdmis) 
                    ContextCompat.getColor(this, R.color.card_granted) 
                else 
                    ContextCompat.getColor(this, R.color.card_denied)
            )
            
            // Animation
            binding.cardResult.alpha = 0f
            binding.cardResult.animate()
                .alpha(1f)
                .setDuration(300)
                .start()
        }
    }
    
    private fun updateUI(processing: Boolean) {
        runOnUiThread {
            binding.btnCapture.isEnabled = !processing
            binding.progressBar.visibility = if (processing) 
                android.view.View.VISIBLE 
            else 
                android.view.View.GONE
                
            if (processing) {
                binding.tvResult.text = "Analyse en cours..."
                binding.tvResult.setTextColor(ContextCompat.getColor(this, R.color.text_secondary))
            }
        }
    }
    
    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        faceClassifier.close()
        faceDetector.close()
    }
}
