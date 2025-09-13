import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
import cv2
from PIL import Image
import os
import plotly.express as px
import plotly.graph_objects as go
from config import *

# Page configuration
st.set_page_config(
    page_title=STREAMLIT_TITLE,
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 3rem;
    }
    .prediction-box {
        background-color: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 2rem 0;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class TuberculosisPredictor:
    def __init__(self):
        self.model = None
        self.model_name = None
        self.load_available_models()
    
    def load_available_models(self):
        """Load available trained models"""
        self.available_models = {}
        models_dir = "models"
        
        if os.path.exists(models_dir):
            for file in os.listdir(models_dir):
                if file.endswith('_final.h5'):
                    model_name = file.replace('_final.h5', '')
                    self.available_models[model_name] = os.path.join(models_dir, file)
    
    def load_model(self, model_name):
        """Load a specific model"""
        if model_name in self.available_models:
            try:
                self.model = tf.keras.models.load_model(self.available_models[model_name])
                self.model_name = model_name
                return True
            except Exception as e:
                st.error(f"Error loading model {model_name}: {str(e)}")
                return False
        else:
            st.error(f"Model {model_name} not found!")
            return False
    
    def preprocess_image(self, img):
        """Preprocess image for prediction"""
        # Resize image
        img = img.resize(IMG_SIZE)
        
        # Convert to array
        img_array = image.img_to_array(img)
        
        # Expand dimensions
        img_array = np.expand_dims(img_array, axis=0)
        
        # Normalize
        img_array = img_array / 255.0
        
        return img_array
    
    def predict(self, img):
        """Make prediction on image"""
        if self.model is None:
            return None, "No model loaded"
        
        try:
            # Preprocess image
            processed_img = self.preprocess_image(img)
            
            # Make prediction
            prediction = self.model.predict(processed_img, verbose=0)
            
            # Get class probabilities
            normal_prob = prediction[0][0]
            tb_prob = prediction[0][1]
            
            # Determine predicted class
            predicted_class = "Normal" if normal_prob > tb_prob else "Tuberculosis"
            confidence = max(normal_prob, tb_prob)
            
            return {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'normal_probability': normal_prob,
                'tb_probability': tb_prob
            }, None
            
        except Exception as e:
            return None, str(e)

def main():
    # Header
    st.markdown('<h1 class="main-header">🫁 Tuberculosis Detection System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload a chest X-ray image to detect tuberculosis using AI</p>', unsafe_allow_html=True)
    
    # Initialize predictor
    if 'predictor' not in st.session_state:
        st.session_state.predictor = TuberculosisPredictor()
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Model Selection")
        
        # Model selection
        if st.session_state.predictor.available_models:
            selected_model = st.selectbox(
                "Choose a model:",
                list(st.session_state.predictor.available_models.keys()),
                help="Select the trained model to use for prediction"
            )
            
            if st.button("Load Model"):
                with st.spinner("Loading model..."):
                    success = st.session_state.predictor.load_model(selected_model)
                    if success:
                        st.success(f"✅ {selected_model.upper()} model loaded successfully!")
                    else:
                        st.error("❌ Failed to load model")
        else:
            st.warning("⚠️ No trained models found. Please train models first.")
            st.info("Run: python models.py")
        
        st.header("📊 Model Information")
        if st.session_state.predictor.model is not None:
            st.success(f"✅ Model: {st.session_state.predictor.model_name.upper()}")
            st.info(f"Input shape: {st.session_state.predictor.model.input_shape}")
            st.info(f"Output shape: {st.session_state.predictor.model.output_shape}")
        else:
            st.warning("No model loaded")
        
        st.header("ℹ️ About")
        st.markdown("""
        This application uses deep learning models to detect tuberculosis in chest X-ray images.
        
        **Features:**
        - Multiple CNN architectures
        - Real-time prediction
        - Confidence scoring
        - Visual analysis
        
        **Instructions:**
        1. Select a trained model
        2. Upload a chest X-ray image
        3. View prediction results
        """)
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a chest X-ray image",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a chest X-ray image in JPG, JPEG, or PNG format"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Image information
            st.subheader("📋 Image Information")
            st.write(f"**Format:** {image.format}")
            st.write(f"**Size:** {image.size}")
            st.write(f"**Mode:** {image.mode}")
    
    with col2:
        st.header("🔍 Prediction Results")
        
        if uploaded_file is not None and st.session_state.predictor.model is not None:
            # Make prediction
            if st.button("🔬 Analyze Image", type="primary"):
                with st.spinner("Analyzing image..."):
                    result, error = st.session_state.predictor.predict(image)
                
                if error:
                    st.error(f"❌ Prediction error: {error}")
                else:
                    # Display results
                    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                    
                    # Predicted class
                    st.subheader("🎯 Prediction")
                    predicted_class = result['predicted_class']
                    confidence = result['confidence']
                    
                    if predicted_class == "Tuberculosis":
                        st.markdown(f"**Result:** <span style='color: #dc3545; font-weight: bold;'>⚠️ {predicted_class} Detected</span>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"**Result:** <span style='color: #28a745; font-weight: bold;'>✅ {predicted_class}</span>", unsafe_allow_html=True)
                    
                    # Confidence level
                    if confidence >= 0.8:
                        confidence_class = "confidence-high"
                    elif confidence >= 0.6:
                        confidence_class = "confidence-medium"
                    else:
                        confidence_class = "confidence-low"
                    
                    st.markdown(f"**Confidence:** <span class='{confidence_class}'>{confidence:.2%}</span>", unsafe_allow_html=True)
                    
                    # Probability breakdown
                    st.subheader("📊 Probability Breakdown")
                    
                    # Create probability chart
                    prob_data = {
                        'Class': ['Normal', 'Tuberculosis'],
                        'Probability': [result['normal_probability'], result['tb_probability']]
                    }
                    
                    fig = px.bar(
                        prob_data, 
                        x='Class', 
                        y='Probability',
                        color='Class',
                        color_discrete_map={'Normal': '#28a745', 'Tuberculosis': '#dc3545'},
                        title="Class Probabilities"
                    )
                    fig.update_layout(
                        yaxis_title="Probability",
                        xaxis_title="",
                        showlegend=False,
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Detailed probabilities
                    col_prob1, col_prob2 = st.columns(2)
                    with col_prob1:
                        st.metric("Normal", f"{result['normal_probability']:.2%}")
                    with col_prob2:
                        st.metric("Tuberculosis", f"{result['tb_probability']:.2%}")
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Interpretation
                    st.subheader("💡 Interpretation")
                    if predicted_class == "Tuberculosis":
                        st.warning("⚠️ **Tuberculosis detected!** Please consult with a healthcare professional for further evaluation and treatment.")
                    else:
                        st.success("✅ **No tuberculosis detected.** The image appears to show normal chest X-ray findings.")
                    
                    # Disclaimer
                    st.markdown("""
                    <div class="info-box">
                    <strong>⚠️ Medical Disclaimer:</strong><br>
                    This AI system is for research and educational purposes only. 
                    It should not be used as a substitute for professional medical diagnosis, 
                    treatment, or advice. Always consult with qualified healthcare professionals 
                    for medical decisions.
                    </div>
                    """, unsafe_allow_html=True)
        
        elif uploaded_file is not None and st.session_state.predictor.model is None:
            st.warning("⚠️ Please load a model first to make predictions.")
        
        else:
            st.info("👆 Upload an image to get started")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>🫁 Tuberculosis Detection System | Powered by Deep Learning | 
        <a href='#' style='color: #1f77b4;'>GitHub</a> | 
        <a href='#' style='color: #1f77b4;'>Documentation</a></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
