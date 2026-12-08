package com.example.faceclassifier

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.os.Bundle
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.example.faceclassifier.databinding.ActivityMainBinding
import org.opencv.android.OpenCVLoader
import java.io.ByteArrayOutputStream
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var faceDetector: FaceDetector
    private lateinit var faceClassifier: FaceClassifier
    private var imageCapture: ImageCapture? = null

    companion object {
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = arrayOf(Manifest.permission.CAMERA)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // Initialiser OpenCV
        if (!OpenCVLoader.initDebug()) {
            Toast.makeText(this, "Erreur d'initialisation OpenCV", Toast.LENGTH_LONG).show()
            finish()
            return
        }

        // Initialiser les détecteurs
        faceDetector = FaceDetector(this)
        faceClassifier = FaceClassifier(this)

        // Vérifier les permissions
        if (allPermissionsGranted()) {
            startCamera()
        } else {
            ActivityCompat.requestPermissions(
                this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS
            )
        }

        // Bouton d'analyse - Essayez différents IDs possibles
        try {
            // Tentative avec btnAnalyze
            binding.root.findViewById<android.widget.Button>(
                resources.getIdentifier("btnAnalyze", "id", packageName)
            )?.setOnClickListener {
                captureAndAnalyze()
            } ?: run {
                // Si btnAnalyze n'existe pas, chercher d'autres IDs communs
                val buttonIds = listOf("button", "analyseButton", "captureButton", "btnCapture")
                for (id in buttonIds) {
                    val resId = resources.getIdentifier(id, "id", packageName)
                    if (resId != 0) {
                        findViewById<android.widget.Button>(resId)?.setOnClickListener {
                            captureAndAnalyze()
                        }
                        break
                    }
                }
            }
        } catch (e: Exception) {
            Toast.makeText(this, "Bouton non trouvé - vérifiez activity_main.xml", Toast.LENGTH_LONG).show()
        }

        cameraExecutor = Executors.newSingleThreadExecutor()
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            val cameraProvider: ProcessCameraProvider = cameraProviderFuture.get()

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
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    this, cameraSelector, preview, imageCapture
                )
            } catch (exc: Exception) {
                Toast.makeText(this, "Erreur de démarrage caméra", Toast.LENGTH_SHORT).show()
            }

        }, ContextCompat.getMainExecutor(this))
    }

    private fun captureAndAnalyze() {
        val imageCapture = imageCapture ?: return

        imageCapture.takePicture(
            ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    val bitmap = imageProxyToBitmap(image)
                    image.close()
                    
                    if (bitmap != null) {
                        processImage(bitmap)
                    } else {
                        showError("Erreur de conversion d'image")
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    showError("Erreur de capture: ${exception.message}")
                }
            }
        )
    }

    private fun imageProxyToBitmap(image: ImageProxy): Bitmap? {
        return try {
            val format = image.format
            
            when (format) {
                ImageFormat.JPEG -> {
                    val buffer = image.planes[0].buffer
                    val bytes = ByteArray(buffer.remaining())
                    buffer.get(bytes)
                    BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                }
                ImageFormat.YUV_420_888 -> {
                    val yBuffer = image.planes[0].buffer
                    val uBuffer = image.planes[1].buffer
                    val vBuffer = image.planes[2].buffer

                    val ySize = yBuffer.remaining()
                    val uSize = uBuffer.remaining()
                    val vSize = vBuffer.remaining()

                    val nv21 = ByteArray(ySize + uSize + vSize)

                    yBuffer.get(nv21, 0, ySize)
                    vBuffer.get(nv21, ySize, vSize)
                    uBuffer.get(nv21, ySize + vSize, uSize)

                    val yuvImage = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
                    val out = ByteArrayOutputStream()
                    yuvImage.compressToJpeg(Rect(0, 0, image.width, image.height), 100, out)
                    val imageBytes = out.toByteArray()
                    BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
                }
                else -> {
                    null
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
            null
        }
    }

    private fun processImage(bitmap: Bitmap) {
        try {
            // Extraire le visage
            val faceBitmap = faceDetector.extractFace(bitmap)
            
            if (faceBitmap == null) {
                showError("Aucun visage détecté")
                return
            }

            // Afficher le visage extrait
            binding.extractedFaceImageView.setImageBitmap(faceBitmap)
            
            // Classifier le visage
            val result = faceClassifier.classify(faceBitmap)
            
            // Afficher les résultats
            displayResult(result)
            
        } catch (e: Exception) {
            showError("Erreur: ${e.message}")
        }
    }

    private fun displayResult(result: FaceClassifier.ClassificationResult) {
        runOnUiThread {
            binding.tvResult.text = result.label
            binding.tvConfidence.text = "${(result.confidence * 100).toInt()}%"
            binding.tvLogit.text = "Logit: ${"%.3f".format(result.logit)}"
            
            // Couleur selon le résultat
            val color = if (result.label == "Admis") {
                android.graphics.Color.parseColor("#4CAF50") // Vert
            } else {
                android.graphics.Color.parseColor("#F44336") // Rouge
            }
            binding.tvResult.setTextColor(color)
        }
    }

    private fun showError(message: String) {
        runOnUiThread {
            binding.tvResult.text = message
            binding.tvResult.setTextColor(android.graphics.Color.parseColor("#F44336"))
            binding.tvConfidence.text = "0%"
            binding.tvLogit.text = "Logit: 0.0"
            binding.extractedFaceImageView.setImageBitmap(null)
            Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
        }
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CODE_PERMISSIONS) {
            if (allPermissionsGranted()) {
                startCamera()
            } else {
                Toast.makeText(this, "Permissions caméra requises", Toast.LENGTH_SHORT).show()
                finish()
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
    }
}