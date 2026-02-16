"""
Beautiful Gradio Web Interface for Lung Cancer Classification.
Modern, responsive UI with GradCAM visualization support.
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import cv2

from src.config import CLASS_NAMES, CLASS_COLORS, get_model_path, MODELS_DIR
from src.model import LungCancerDenseNet, create_model, GradCAM
from src.dataset import get_single_image_transform
from src.predict import Predictor

# Global predictor instance
predictor = None


def load_model():
    """Load the trained model."""
    global predictor
    
    model_path = get_model_path("best_model")
    
    if model_path.exists():
        try:
            predictor = Predictor(checkpoint_path=str(model_path))
            return True, "✅ Model loaded successfully!"
        except Exception as e:
            return False, f"❌ Error loading model: {str(e)}"
    else:
        return False, "⚠️ No trained model found. Please train a model first."


def create_probability_chart(probabilities: dict) -> plt.Figure:
    """Create a beautiful probability bar chart."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Sort by probability
    sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    classes = [x[0] for x in sorted_probs]
    values = [x[1] for x in sorted_probs]
    
    # Color intensity based on probability
    colors = []
    for i, (cls, _) in enumerate(sorted_probs):
        idx = CLASS_NAMES.index(cls)
        colors.append(CLASS_COLORS[idx])
    
    bars = ax.barh(range(len(classes)), values, color=colors, height=0.6)
    
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_xlabel('Probability', fontsize=12, fontweight='bold')
    ax.set_title('Classification Probabilities', fontsize=14, fontweight='bold', pad=15)
    
    # Add value labels
    for bar, value in zip(bars, values):
        ax.text(
            value + 0.02, bar.get_y() + bar.get_height()/2,
            f'{value*100:.1f}%',
            va='center', fontsize=11, fontweight='bold'
        )
    
    # Style
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(left=False)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    return fig


def predict_image(image, show_gradcam: bool = True):
    """
    Predict lung cancer stage from input image.
    
    Args:
        image: Input image (numpy array from Gradio)
        show_gradcam: Whether to generate GradCAM visualization
        
    Returns:
        Tuple of (result_text, gradcam_image, probability_chart)
    """
    global predictor
    
    if predictor is None:
        success, message = load_model()
        if not success:
            return message, None, None
    
    if image is None:
        return "⚠️ Please upload an image first.", None, None
    
    try:
        # Convert to PIL Image
        if isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image).convert("RGB")
        else:
            pil_image = image.convert("RGB")
        
        # Get prediction
        prediction = predictor.predict(pil_image)
        
        # Format result
        result_lines = [
            f"## 🔬 Prediction Results\n",
            f"### **Predicted Class:** {prediction['predicted_class']}",
            f"### **Confidence:** {prediction['confidence']*100:.2f}%\n",
            "---",
            "### 📊 Detailed Probabilities:\n"
        ]
        
        for cls, prob in sorted(prediction['probabilities'].items(), 
                                 key=lambda x: x[1], reverse=True):
            emoji = "🔴" if prob > 0.5 else "🟡" if prob > 0.2 else "🟢"
            result_lines.append(f"{emoji} **{cls}:** {prob*100:.2f}%")
        
        result_text = "\n".join(result_lines)
        
        # Generate GradCAM if requested
        gradcam_image = None
        if show_gradcam:
            try:
                _, gradcam_overlay = predictor.predict_with_gradcam(pil_image)
                gradcam_image = gradcam_overlay
            except Exception as e:
                print(f"GradCAM error: {e}")
                gradcam_image = np.array(pil_image)
        
        # Create probability chart
        prob_chart = create_probability_chart(prediction['probabilities'])
        
        return result_text, gradcam_image, prob_chart
        
    except Exception as e:
        return f"❌ Error during prediction: {str(e)}", None, None


def create_demo_mode_result():
    """Create a demo result when no model is available."""
    demo_probs = {
        "Normal Lung Tissue": 0.05,
        "Benign Lung Tumors": 0.08,
        "Malignant Lung Tumors": 0.12,
        "Lung Adenocarcinoma": 0.65,
        "Squamous Cell Carcinoma": 0.07,
        "Large Cell Carcinoma": 0.03
    }
    
    result = """## 🎮 Demo Mode (No trained model)

### **Simulated Prediction:** Lung Adenocarcinoma
### **Confidence:** 65.00%

---
*Train a model to get real predictions!*
"""
    
    return result, None, create_probability_chart(demo_probs)


# Custom CSS for beautiful UI
custom_css = """
/* Main container */
.gradio-container {
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
    max-width: 1400px !important;
    margin: auto !important;
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%) !important;
}

/* Header styling */
.header-container {
    text-align: center;
    padding: 2rem;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 20px;
    margin-bottom: 2rem;
    box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
}

.header-title {
    color: white;
    font-size: 2.5rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
}

.header-subtitle {
    color: rgba(255,255,255,0.9);
    font-size: 1.1rem;
}

/* Card styling */
.card {
    background: rgba(255, 255, 255, 0.05) !important;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 16px;
    padding: 1.5rem;
}

/* Button styling */
.primary-btn {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    padding: 12px 32px !important;
    border-radius: 12px !important;
    font-size: 1.1rem !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
}

.primary-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6) !important;
}

/* Image upload area */
.image-upload {
    border: 2px dashed rgba(102, 126, 234, 0.5) !important;
    border-radius: 16px !important;
    background: rgba(102, 126, 234, 0.05) !important;
    transition: all 0.3s ease !important;
}

.image-upload:hover {
    border-color: #667eea !important;
    background: rgba(102, 126, 234, 0.1) !important;
}

/* Result markdown */
.result-markdown {
    background: rgba(255, 255, 255, 0.03) !important;
    padding: 1.5rem !important;
    border-radius: 12px !important;
    border-left: 4px solid #667eea !important;
}

/* Class indicator colors */
.class-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin-top: 1rem;
}

.class-card {
    padding: 1rem;
    border-radius: 10px;
    text-align: center;
    font-weight: 500;
    color: white;
    font-size: 0.9rem;
}

/* Tabs styling */
.tabs {
    background: transparent !important;
}

.tab-selected {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important;
}

/* Footer */
.footer {
    text-align: center;
    padding: 1rem;
    color: rgba(255, 255, 255, 0.6);
    font-size: 0.9rem;
}

/* Animations */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

.animate-fade {
    animation: fadeIn 0.5s ease-out;
}

/* Dark theme overrides */
.dark {
    --primary-color: #667eea;
    --secondary-color: #764ba2;
}

/* Responsive adjustments */
@media (max-width: 768px) {
    .header-title {
        font-size: 1.8rem;
    }
    .class-grid {
        grid-template-columns: repeat(2, 1fr);
    }
}
"""

# Build the Gradio interface
def create_interface():
    """Create the Gradio interface."""
    
    with gr.Blocks(
        title="🫁 Lung Cancer Classification",
        css=custom_css,
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="purple",
            neutral_hue="slate",
            font=gr.themes.GoogleFont("Inter")
        )
    ) as demo:
        
        # Header
        gr.HTML("""
        <div class="header-container">
            <div class="header-title">🫁 Lung Cancer Classification</div>
            <div class="header-subtitle">
                AI-Powered Detection using DenseNet Deep Learning
            </div>
        </div>
        """)
        
        # Description
        gr.Markdown("""
        > 🔬 **Upload X-ray or CT scan images** to classify lung conditions using our advanced DenseNet model.
        > The system can identify **6 different lung conditions** with GradCAM visualization to explain predictions.
        """)
        
        with gr.Row():
            # Left column - Input
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Upload Image")
                
                image_input = gr.Image(
                    label="Lung X-ray / CT Scan",
                    type="numpy",
                    height=350,
                    elem_classes=["image-upload"]
                )
                
                with gr.Row():
                    gradcam_checkbox = gr.Checkbox(
                        label="🔥 Show GradCAM Heatmap",
                        value=True,
                        info="Visualize which regions influence the prediction"
                    )
                
                predict_btn = gr.Button(
                    "🔍 Analyze Image",
                    variant="primary",
                    size="lg",
                    elem_classes=["primary-btn"]
                )
                
                # Class legend
                gr.Markdown("### 📋 Detectable Conditions")
                gr.HTML(f"""
                <div class="class-grid">
                    <div class="class-card" style="background: {CLASS_COLORS[0]};">Normal Lung</div>
                    <div class="class-card" style="background: {CLASS_COLORS[1]};">Benign Tumor</div>
                    <div class="class-card" style="background: {CLASS_COLORS[2]};">Malignant Tumor</div>
                    <div class="class-card" style="background: {CLASS_COLORS[3]};">Adenocarcinoma</div>
                    <div class="class-card" style="background: {CLASS_COLORS[4]};">Squamous Cell</div>
                    <div class="class-card" style="background: {CLASS_COLORS[5]};">Large Cell</div>
                </div>
                """)
            
            # Right column - Results
            with gr.Column(scale=1):
                gr.Markdown("### 📊 Analysis Results")
                
                with gr.Tabs():
                    with gr.Tab("🔬 Prediction"):
                        result_output = gr.Markdown(
                            value="*Upload an image and click 'Analyze' to see results*",
                            elem_classes=["result-markdown"]
                        )
                    
                    with gr.Tab("🔥 GradCAM"):
                        gradcam_output = gr.Image(
                            label="GradCAM Visualization",
                            type="numpy",
                            height=300
                        )
                        gr.Markdown("""
                        *GradCAM highlights regions the model focuses on for its prediction. 
                        Red areas indicate high importance.*
                        """)
                    
                    with gr.Tab("📈 Probabilities"):
                        probability_plot = gr.Plot(
                            label="Class Probabilities"
                        )
        
        # Example images section
        gr.Markdown("### 📷 Example Images")
        gr.Markdown("*Click on an example to test the model*")
        
        # Connect the prediction function
        predict_btn.click(
            fn=predict_image,
            inputs=[image_input, gradcam_checkbox],
            outputs=[result_output, gradcam_output, probability_plot]
        )
        
        # Also predict when image is uploaded
        image_input.change(
            fn=predict_image,
            inputs=[image_input, gradcam_checkbox],
            outputs=[result_output, gradcam_output, probability_plot]
        )
        
        # Footer
        gr.HTML("""
        <div class="footer">
            <p>🏥 <strong>Lung Cancer Classification System</strong> | Powered by DenseNet & PyTorch</p>
            <p>⚠️ This tool is for research purposes only. Always consult with medical professionals for diagnosis.</p>
        </div>
        """)
        
        # Instructions accordion
        with gr.Accordion("📖 How to Use", open=False):
            gr.Markdown("""
            ### Getting Started
            
            1. **Upload an Image**: Click the upload area or drag-and-drop a lung X-ray or CT scan image
            2. **Enable GradCAM** (optional): Check the box to see which regions influenced the prediction
            3. **Click Analyze**: The model will classify the image into one of 6 categories
            4. **Review Results**: Check the prediction, confidence score, and probability distribution
            
            ### Model Information
            
            - **Architecture**: DenseNet (Dense Convolutional Network)
            - **Input Size**: 224 × 224 pixels
            - **Classes**: 6 lung conditions
            - **Visualization**: GradCAM for interpretability
            
            ### Tips for Best Results
            
            - Use high-quality medical imaging
            - Ensure the lung area is clearly visible
            - DICOM, PNG, and JPEG formats are supported
            """)
    
    return demo


def main():
    """Launch the Gradio application."""
    print("=" * 60)
    print("🫁 LUNG CANCER CLASSIFICATION - WEB INTERFACE")
    print("=" * 60)
    
    # Try to load model
    success, message = load_model()
    print(f"\n{message}")
    
    if not success:
        print("\n⚠️  Running in demo mode. Train a model for real predictions.")
        print("   Run: python train_model.py")
    
    # Create and launch interface
    demo = create_interface()
    
    print("\n🚀 Launching web interface...")
    print("   Open http://localhost:7860 in your browser\n")
    
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        favicon_path=None
    )


if __name__ == "__main__":
    main()
