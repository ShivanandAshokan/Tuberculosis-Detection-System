#!/usr/bin/env python3
"""
Test script to verify the tuberculosis detection system
"""

import os
import sys
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt

def test_imports():
    """Test if all required modules can be imported"""
    print("🔍 Testing imports...")
    
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow: {tf.__version__}")
    except ImportError as e:
        print(f"❌ TensorFlow import failed: {e}")
        return False
    
    try:
        import streamlit as st
        print(f"✅ Streamlit: {st.__version__}")
    except ImportError as e:
        print(f"❌ Streamlit import failed: {e}")
        return False
    
    try:
        import cv2
        print(f"✅ OpenCV: {cv2.__version__}")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False
    
    try:
        import sklearn
        print(f"✅ Scikit-learn: {sklearn.__version__}")
    except ImportError as e:
        print(f"❌ Scikit-learn import failed: {e}")
        return False
    
    return True

def test_dataset():
    """Test if dataset is properly structured"""
    print("\n📁 Testing dataset structure...")
    
    dataset_path = "Dataset of Tuberculosis Chest X-rays Images"
    normal_path = os.path.join(dataset_path, "Normal Chest X-rays")
    tb_path = os.path.join(dataset_path, "TB Chest X-rays")
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset directory not found: {dataset_path}")
        return False
    
    if not os.path.exists(normal_path):
        print(f"❌ Normal images directory not found: {normal_path}")
        return False
    
    if not os.path.exists(tb_path):
        print(f"❌ TB images directory not found: {tb_path}")
        return False
    
    # Count images
    normal_files = [f for f in os.listdir(normal_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    tb_files = [f for f in os.listdir(tb_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"✅ Normal images: {len(normal_files)}")
    print(f"✅ TB images: {len(tb_files)}")
    print(f"✅ Total images: {len(normal_files) + len(tb_files)}")
    
    if len(normal_files) == 0 or len(tb_files) == 0:
        print("❌ No images found in dataset directories")
        return False
    
    return True

def test_data_preprocessing():
    """Test data preprocessing functionality"""
    print("\n🔄 Testing data preprocessing...")
    
    try:
        from data_preprocessing import DataPreprocessor
        
        preprocessor = DataPreprocessor()
        
        # Test with a small sample
        print("Loading sample data...")
        images, labels = preprocessor.load_and_preprocess_data()
        
        print(f"✅ Images shape: {images.shape}")
        print(f"✅ Labels shape: {labels.shape}")
        print(f"✅ Image data type: {images.dtype}")
        print(f"✅ Labels unique: {np.unique(labels)}")
        
        # Test data splitting
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.split_data(images, labels)
        
        print(f"✅ Train set: {len(X_train)} images")
        print(f"✅ Validation set: {len(X_val)} images")
        print(f"✅ Test set: {len(X_test)} images")
        
        return True
        
    except Exception as e:
        print(f"❌ Data preprocessing test failed: {e}")
        return False

def test_model_creation():
    """Test model creation functionality"""
    print("\n🤖 Testing model creation...")
    
    try:
        from models import TuberculosisModel
        
        # Test ResNet50 model creation
        model = TuberculosisModel('resnet50')
        model.model = model.create_model()
        model.compile_model()
        
        print(f"✅ ResNet50 model created successfully")
        print(f"✅ Input shape: {model.model.input_shape}")
        print(f"✅ Output shape: {model.model.output_shape}")
        print(f"✅ Total parameters: {model.model.count_params():,}")
        
        # Test VGG16 model creation
        model_vgg = TuberculosisModel('vgg16')
        model_vgg.model = model_vgg.create_model()
        model_vgg.compile_model()
        
        print(f"✅ VGG16 model created successfully")
        print(f"✅ Total parameters: {model_vgg.model.count_params():,}")
        
        # Test EfficientNet model creation
        model_eff = TuberculosisModel('efficientnet')
        model_eff.model = model_eff.create_model()
        model_eff.compile_model()
        
        print(f"✅ EfficientNet model created successfully")
        print(f"✅ Total parameters: {model_eff.model.count_params():,}")
        
        return True
        
    except Exception as e:
        print(f"❌ Model creation test failed: {e}")
        return False

def test_streamlit_app():
    """Test if Streamlit app can be imported"""
    print("\n🌐 Testing Streamlit app...")
    
    try:
        # Test if app.py can be imported
        import app
        print("✅ Streamlit app imports successfully")
        
        # Test predictor class
        predictor = app.TuberculosisPredictor()
        print("✅ TuberculosisPredictor class created")
        
        return True
        
    except Exception as e:
        print(f"❌ Streamlit app test failed: {e}")
        return False

def create_test_image():
    """Create a test image for prediction testing"""
    print("\n🖼️ Creating test image...")
    
    try:
        # Create a simple test image
        test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Save as PNG
        img = Image.fromarray(test_image)
        img.save('test_image.png')
        
        print("✅ Test image created: test_image.png")
        return True
        
    except Exception as e:
        print(f"❌ Test image creation failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Tuberculosis Detection System - Test Suite")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Dataset Test", test_dataset),
        ("Data Preprocessing Test", test_data_preprocessing),
        ("Model Creation Test", test_model_creation),
        ("Streamlit App Test", test_streamlit_app),
        ("Test Image Creation", create_test_image)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        if test_func():
            passed += 1
            print(f"✅ {test_name} PASSED")
        else:
            print(f"❌ {test_name} FAILED")
    
    print(f"\n{'='*50}")
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
        print("\n🚀 Next steps:")
        print("1. Run: python run_training.py")
        print("2. Or run: streamlit run app.py")
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        print("Make sure all dependencies are installed: pip install -r requirements.txt")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
