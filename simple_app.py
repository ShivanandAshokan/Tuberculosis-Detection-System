import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Page configuration
st.set_page_config(
    page_title="Tuberculosis Detection System",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add custom CSS for accessibility improvements
st.markdown("""
<style>
    /* Fix button accessibility issues */
    .stButton > button {
        min-height: 2.5rem;
        min-width: 2.5rem;
    }
    
    /* Add proper focus indicators */
    .stButton > button:focus {
        outline: 2px solid #1f77b4;
        outline-offset: 2px;
    }
    
    /* Improve form element accessibility */
    .stFileUploader > div > div > input[type="file"] {
        position: absolute;
        opacity: 0;
        width: 100%;
        height: 100%;
        cursor: pointer;
    }
    
    /* Add proper labels for screen readers */
    .stSelectbox > div > div > div {
        position: relative;
    }
    
    /* Improve color contrast */
    .main-header {
        color: #1a5f8a !important;
    }
    
    /* Ensure proper heading hierarchy */
    h1, h2, h3, h4, h5, h6 {
        color: #1a5f8a;
    }
</style>
""", unsafe_allow_html=True)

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
    .prediction-box {
        background-color: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 2rem 0;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class SimpleTuberculosisPredictor:
    def __init__(self):
        self.model = None
        self.is_trained = False
        
    def extract_features(self, image):
        """Extract simple features from image"""
        try:
            # Ensure image is numpy array
            if not isinstance(image, np.ndarray):
                image = np.array(image)
            
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            
            # Resize to standard size
            gray = cv2.resize(gray, (64, 64))
            
            # Extract basic features
            features = []
            
            # Mean and std
            features.append(np.mean(gray))
            features.append(np.std(gray))
            
            # Histogram features
            hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
            features.extend(hist.flatten())
            
            # Texture features (simplified)
            features.append(np.var(gray))
            features.append(np.median(gray))
            
            # Edge features
            edges = cv2.Canny(gray, 50, 150)
            features.append(np.sum(edges > 0))
            
            return np.array(features)
            
        except Exception as e:
            print(f"Error in extract_features: {e}")
            # Return default features if extraction fails
            return np.zeros(25)  # 25 features total
    
    def train_model(self, X, y):
        """Train a simple Random Forest model"""
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X, y)
        self.is_trained = True
        return self.model
    
    def predict(self, image):
        """Make prediction on image"""
        if not self.is_trained:
            return None, "Model not trained yet"
        
        try:
            # Convert PIL image to numpy array if needed
            if hasattr(image, 'mode'):
                # PIL Image
                image_array = np.array(image)
            else:
                # Already numpy array
                image_array = image
            
            # Ensure it's RGB format
            if len(image_array.shape) == 3 and image_array.shape[2] == 3:
                # Already RGB
                pass
            elif len(image_array.shape) == 3 and image_array.shape[2] == 4:
                # RGBA to RGB
                image_array = image_array[:, :, :3]
            else:
                # Convert to RGB
                image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2RGB)
            
            features = self.extract_features(image_array)
            features = features.reshape(1, -1)
            
            prediction = self.model.predict(features)[0]
            probability = self.model.predict_proba(features)[0]
            
            predicted_class = "Normal" if prediction == 0 else "Tuberculosis"
            confidence = max(probability)
            
            return {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'normal_probability': probability[0],
                'tb_probability': probability[1]
            }, None
            
        except Exception as e:
            return None, str(e)

def load_sample_data():
    """Load sample data for demonstration"""
    dataset_path = "Dataset of Tuberculosis Chest X-rays Images"
    normal_path = os.path.join(dataset_path, "Normal Chest X-rays")
    tb_path = os.path.join(dataset_path, "TB Chest X-rays")
    
    if not os.path.exists(normal_path) or not os.path.exists(tb_path):
        return None, None, "Dataset not found"
    
    # Load a few sample images
    images = []
    labels = []
    
    # Load normal images
    normal_files = [f for f in os.listdir(normal_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:50]
    for file in normal_files:
        img_path = os.path.join(normal_path, file)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
            labels.append(0)
    
    # Load TB images
    tb_files = [f for f in os.listdir(tb_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:50]
    for file in tb_files:
        img_path = os.path.join(tb_path, file)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
            labels.append(1)
    
    return images, labels, None

def main():
    # Header
    st.markdown('<h1 class="main-header" role="banner">🫁 Tuberculosis Detection System</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;" role="contentinfo">Simple ML-based TB Detection (Demo Version)</p>', unsafe_allow_html=True)
    
    # Initialize predictor
    if 'predictor' not in st.session_state:
        st.session_state.predictor = SimpleTuberculosisPredictor()
    
    # Sidebar
    with st.sidebar:
        st.markdown('<nav role="navigation" aria-label="Model controls">', unsafe_allow_html=True)
        st.header("🔧 Model Training")
        
        if st.button("🚀 Train Model (Sample Data)", help="Click to train the model using sample data from the dataset"):
            with st.spinner("Loading sample data and training model..."):
                images, labels, error = load_sample_data()
                
                if error:
                    st.error(f"Error: {error}")
                else:
                    # Extract features
                    features = []
                    for img in images:
                        feat = st.session_state.predictor.extract_features(img)
                        features.append(feat)
                    
                    X = np.array(features)
                    y = np.array(labels)
                    
                    # Train model
                    model = st.session_state.predictor.train_model(X, y)
                    
                    # Calculate accuracy
                    y_pred = model.predict(X)
                    accuracy = accuracy_score(y, y_pred)
                    
                    st.success(f"✅ Model trained successfully!")
                    st.info(f"Training Accuracy: {accuracy:.2%}")
                    st.info(f"Training samples: {len(images)}")
        
        st.header("ℹ️ About")
        st.markdown("""
        This is a simplified demo version using:
        - Random Forest classifier
        - Basic image features
        - Sample data training
        
        **Note**: This is for demonstration purposes only.
        For production use, deep learning models are recommended.
        """)
        st.markdown('</nav>', unsafe_allow_html=True)
    
    # Main content
    st.markdown('<main role="main" aria-label="Tuberculosis detection interface">', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Image")
        
        uploaded_file = st.file_uploader(
            "Choose a chest X-ray image",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a chest X-ray image in JPG, JPEG, or PNG format",
            label_visibility="visible"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
    
    with col2:
        st.header("🔍 Prediction Results")
        
        if uploaded_file is not None and st.session_state.predictor.is_trained:
            if st.button("🔬 Analyze Image", type="primary", help="Click to analyze the uploaded image for tuberculosis detection"):
                with st.spinner("Analyzing image..."):
                    result, error = st.session_state.predictor.predict(image)
                
                if error:
                    st.error(f"❌ Prediction error: {error}")
                else:
                    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                    
                    predicted_class = result['predicted_class']
                    confidence = result['confidence']
                    
                    if predicted_class == "Tuberculosis":
                        st.markdown(f"**Result:** <span style='color: #dc3545; font-weight: bold;'>⚠️ {predicted_class} Detected</span>", unsafe_allow_html=True)
                    else:
                        st.markdown(f"**Result:** <span style='color: #28a745; font-weight: bold;'>✅ {predicted_class}</span>", unsafe_allow_html=True)
                    
                    st.markdown(f"**Confidence:** {confidence:.2%}")
                    
                    # Probability chart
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
                    fig.update_layout(showlegend=False, height=400)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Interpretation
                    if predicted_class == "Tuberculosis":
                        st.warning("⚠️ **Tuberculosis detected!** Please consult with a healthcare professional.")
                    else:
                        st.success("✅ **No tuberculosis detected.** The image appears normal.")
        
        elif uploaded_file is not None and not st.session_state.predictor.is_trained:
            st.warning("⚠️ Please train the model first using the sidebar.")
        
        else:
            st.info("👆 Upload an image to get started")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <footer role="contentinfo" style='text-align: center; color: #666;'>
        <p>🫁 Tuberculosis Detection System | Demo Version | 
        <strong>⚠️ For Educational Purposes Only</strong></p>
    </footer>
    """, unsafe_allow_html=True)
    st.markdown('</main>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
