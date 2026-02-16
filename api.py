"""
FastAPI REST API for Lung Cancer Classification.
Production-ready API with async support and comprehensive endpoints.
"""
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Optional
import io
import base64
import uuid

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
import numpy as np
from PIL import Image
import torch

from src.config import CLASS_NAMES, CLASS_COLORS, get_model_path, MODELS_DIR, LOGS_DIR
from src.predict import Predictor

# Initialize FastAPI app
app = FastAPI(
    title="🫁 Lung Cancer Classification API",
    description="""
    ## AI-Powered Lung Cancer Detection from X-Ray and CT Scan Images
    
    This API provides endpoints for classifying lung images using a DenseNet deep learning model.
    
    ### Features:
    - Single image classification
    - Batch processing
    - GradCAM visualization
    - Probability distributions
    - Health monitoring
    
    ### Supported Image Formats:
    - JPEG, PNG, BMP, TIFF
    
    ### Classification Categories:
    1. Normal Lung Tissue
    2. Benign Lung Tumors
    3. Malignant Lung Tumors
    4. Lung Adenocarcinoma
    5. Squamous Cell Carcinoma
    6. Large Cell Carcinoma
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor instance
predictor: Optional[Predictor] = None


# Pydantic models for request/response
class PredictionResult(BaseModel):
    """Response model for single prediction."""
    prediction_id: str = Field(..., description="Unique prediction ID")
    predicted_class: str = Field(..., description="Predicted lung condition")
    predicted_index: int = Field(..., description="Class index (0-5)")
    confidence: float = Field(..., description="Confidence score (0-1)")
    probabilities: dict = Field(..., description="Probabilities for each class")
    timestamp: str = Field(..., description="Prediction timestamp")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class BatchPredictionResult(BaseModel):
    """Response model for batch predictions."""
    batch_id: str = Field(..., description="Unique batch ID")
    total_images: int = Field(..., description="Number of images processed")
    predictions: List[PredictionResult] = Field(..., description="List of predictions")
    timestamp: str = Field(..., description="Batch timestamp")
    total_processing_time_ms: float = Field(..., description="Total processing time")


class GradCAMResult(BaseModel):
    """Response model for GradCAM visualization."""
    prediction: PredictionResult = Field(..., description="Prediction result")
    gradcam_image_base64: str = Field(..., description="Base64 encoded GradCAM heatmap")
    

class HealthStatus(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="API status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_name: str = Field(..., description="Model architecture name")
    device: str = Field(..., description="Computation device (CPU/GPU)")
    classes: List[str] = Field(..., description="Available classification classes")
    timestamp: str = Field(..., description="Current timestamp")


class ModelInfo(BaseModel):
    """Response model for model information."""
    architecture: str
    num_classes: int
    class_names: List[str]
    class_colors: List[str]
    input_size: int
    pretrained: bool


# Startup and shutdown events
@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    global predictor
    
    model_path = get_model_path("best_model")
    
    if model_path.exists():
        try:
            predictor = Predictor(checkpoint_path=str(model_path))
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"⚠️ Failed to load model: {e}")
            print("   API will run in demo mode.")
    else:
        print("⚠️ No trained model found. API running in demo mode.")
        print(f"   Expected model at: {model_path}")


# Helper functions
def create_demo_prediction() -> dict:
    """Create a demo prediction when no model is loaded."""
    demo_probs = {
        "Normal Lung Tissue": 0.05,
        "Benign Lung Tumors": 0.08,
        "Malignant Lung Tumors": 0.12,
        "Lung Adenocarcinoma": 0.65,
        "Squamous Cell Carcinoma": 0.07,
        "Large Cell Carcinoma": 0.03
    }
    
    return {
        "predicted_class": "Lung Adenocarcinoma",
        "predicted_index": 3,
        "confidence": 0.65,
        "probabilities": demo_probs
    }


async def process_image(file: UploadFile) -> Image.Image:
    """Read and validate uploaded image."""
    # Read file content
    content = await file.read()
    
    # Validate file type
    valid_types = {"image/jpeg", "image/png", "image/bmp", "image/tiff"}
    if file.content_type not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Supported: JPEG, PNG, BMP, TIFF"
        )
    
    # Load image
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")
    
    return image


# API Endpoints

@app.get("/", tags=["General"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Lung Cancer Classification API",
        "version": "1.0.0",
        "documentation": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthStatus, tags=["General"])
async def health_check():
    """Check API health and model status."""
    global predictor
    
    device = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
    model_name = predictor.model.model_name if predictor else "Not loaded"
    
    return HealthStatus(
        status="healthy",
        model_loaded=predictor is not None,
        model_name=model_name,
        device=device,
        classes=CLASS_NAMES,
        timestamp=datetime.now().isoformat()
    )


@app.get("/model/info", response_model=ModelInfo, tags=["Model"])
async def model_info():
    """Get information about the loaded model."""
    global predictor
    
    if predictor is None:
        architecture = "densenet121 (not loaded)"
    else:
        architecture = predictor.model.model_name
    
    return ModelInfo(
        architecture=architecture,
        num_classes=len(CLASS_NAMES),
        class_names=CLASS_NAMES,
        class_colors=CLASS_COLORS,
        input_size=224,
        pretrained=True
    )


@app.get("/classes", tags=["Model"])
async def list_classes():
    """List all classification classes."""
    return {
        "num_classes": len(CLASS_NAMES),
        "classes": [
            {
                "index": i,
                "name": name,
                "color": CLASS_COLORS[i]
            }
            for i, name in enumerate(CLASS_NAMES)
        ]
    }


@app.post("/predict", response_model=PredictionResult, tags=["Prediction"])
async def predict_image(file: UploadFile = File(..., description="Lung X-ray or CT scan image")):
    """
    Classify a single lung image.
    
    Upload a lung X-ray or CT scan image to receive a classification prediction
    with confidence scores for all 6 lung conditions.
    """
    global predictor
    import time
    
    start_time = time.time()
    
    # Process image
    image = await process_image(file)
    
    # Make prediction
    if predictor is not None:
        result = predictor.predict(image)
    else:
        result = create_demo_prediction()
    
    processing_time = (time.time() - start_time) * 1000
    
    return PredictionResult(
        prediction_id=str(uuid.uuid4()),
        predicted_class=result["predicted_class"],
        predicted_index=result["predicted_index"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        timestamp=datetime.now().isoformat(),
        processing_time_ms=round(processing_time, 2)
    )


@app.post("/predict/batch", response_model=BatchPredictionResult, tags=["Prediction"])
async def predict_batch(files: List[UploadFile] = File(..., description="Multiple lung images")):
    """
    Classify multiple lung images in a single request.
    
    Upload multiple lung X-ray or CT scan images for batch processing.
    Maximum 10 images per request.
    """
    global predictor
    import time
    
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 images per batch request")
    
    start_time = time.time()
    predictions = []
    
    for file in files:
        try:
            image = await process_image(file)
            
            if predictor is not None:
                result = predictor.predict(image)
            else:
                result = create_demo_prediction()
            
            predictions.append(PredictionResult(
                prediction_id=str(uuid.uuid4()),
                predicted_class=result["predicted_class"],
                predicted_index=result["predicted_index"],
                confidence=result["confidence"],
                probabilities=result["probabilities"],
                timestamp=datetime.now().isoformat(),
                processing_time_ms=0  # Will be updated
            ))
        except HTTPException as e:
            raise e
        except Exception as e:
            predictions.append(PredictionResult(
                prediction_id=str(uuid.uuid4()),
                predicted_class="Error",
                predicted_index=-1,
                confidence=0.0,
                probabilities={},
                timestamp=datetime.now().isoformat(),
                processing_time_ms=0
            ))
    
    total_time = (time.time() - start_time) * 1000
    
    return BatchPredictionResult(
        batch_id=str(uuid.uuid4()),
        total_images=len(files),
        predictions=predictions,
        timestamp=datetime.now().isoformat(),
        total_processing_time_ms=round(total_time, 2)
    )


@app.post("/predict/gradcam", response_model=GradCAMResult, tags=["Prediction"])
async def predict_with_gradcam(file: UploadFile = File(..., description="Lung image for GradCAM visualization")):
    """
    Classify image with GradCAM visualization.
    
    Returns the prediction along with a Base64-encoded GradCAM heatmap
    showing which regions influenced the model's decision.
    """
    global predictor
    import time
    import cv2
    
    start_time = time.time()
    
    # Process image
    image = await process_image(file)
    
    if predictor is not None:
        # Get prediction with GradCAM
        result, gradcam_overlay = predictor.predict_with_gradcam(image)
        
        # Convert GradCAM overlay to base64
        _, buffer = cv2.imencode('.png', cv2.cvtColor(gradcam_overlay, cv2.COLOR_RGB2BGR))
        gradcam_base64 = base64.b64encode(buffer).decode('utf-8')
    else:
        result = create_demo_prediction()
        gradcam_base64 = ""  # No GradCAM in demo mode
    
    processing_time = (time.time() - start_time) * 1000
    
    prediction = PredictionResult(
        prediction_id=str(uuid.uuid4()),
        predicted_class=result["predicted_class"],
        predicted_index=result["predicted_index"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        timestamp=datetime.now().isoformat(),
        processing_time_ms=round(processing_time, 2)
    )
    
    return GradCAMResult(
        prediction=prediction,
        gradcam_image_base64=gradcam_base64
    )


@app.get("/predict/history", tags=["Prediction"])
async def prediction_history():
    """
    Get recent prediction history.
    
    Note: In production, this would retrieve from a database.
    Currently returns a sample response.
    """
    return {
        "message": "Prediction history feature",
        "note": "Connect to a database for persistent history",
        "sample_history": []
    }


# Run with: uvicorn api:app --reload --host 0.0.0.0 --port 8000
if __name__ == "__main__":
    import uvicorn
    
    print("=" * 60)
    print("🫁 LUNG CANCER CLASSIFICATION - REST API")
    print("=" * 60)
    print("\n📖 API Documentation: http://localhost:8000/docs")
    print("📖 ReDoc: http://localhost:8000/redoc")
    print("\n🚀 Starting server...")
    
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
