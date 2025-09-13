#!/usr/bin/env python3
"""
Test script to verify image processing works correctly
"""

import numpy as np
import cv2
from PIL import Image
import os

def test_image_processing():
    """Test image processing functionality"""
    print("🧪 Testing image processing...")
    
    # Create a test image
    test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Test PIL to numpy conversion
    pil_image = Image.fromarray(test_image)
    print("✅ PIL image created")
    
    # Test conversion back to numpy
    image_array = np.array(pil_image)
    print(f"✅ Converted to numpy array: {image_array.shape}")
    
    # Test feature extraction
    from simple_app import SimpleTuberculosisPredictor
    
    predictor = SimpleTuberculosisPredictor()
    
    try:
        features = predictor.extract_features(pil_image)
        print(f"✅ Features extracted: {features.shape}")
        print(f"✅ Feature values: {features[:5]}...")
        
        # Test with numpy array
        features2 = predictor.extract_features(test_image)
        print(f"✅ Features from numpy array: {features2.shape}")
        
        print("✅ All image processing tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Error in feature extraction: {e}")
        return False

def test_with_real_image():
    """Test with a real image from the dataset"""
    print("\n🖼️ Testing with real image...")
    
    dataset_path = "Dataset of Tuberculosis Chest X-rays Images"
    normal_path = os.path.join(dataset_path, "Normal Chest X-rays")
    
    if not os.path.exists(normal_path):
        print("❌ Dataset not found, skipping real image test")
        return False
    
    # Get first image
    files = [f for f in os.listdir(normal_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not files:
        print("❌ No images found in dataset")
        return False
    
    img_path = os.path.join(normal_path, files[0])
    print(f"Testing with: {files[0]}")
    
    try:
        # Load with OpenCV
        img_cv = cv2.imread(img_path)
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        
        # Load with PIL
        img_pil = Image.open(img_path)
        
        # Test both
        from simple_app import SimpleTuberculosisPredictor
        predictor = SimpleTuberculosisPredictor()
        
        features_cv = predictor.extract_features(img_cv)
        features_pil = predictor.extract_features(img_pil)
        
        print(f"✅ OpenCV features: {features_cv.shape}")
        print(f"✅ PIL features: {features_pil.shape}")
        print(f"✅ Features match: {np.allclose(features_cv, features_pil)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error with real image: {e}")
        return False

def main():
    """Run all tests"""
    print("🔍 Image Processing Test Suite")
    print("=" * 40)
    
    test1 = test_image_processing()
    test2 = test_with_real_image()
    
    if test1 and test2:
        print("\n🎉 All tests passed! Image processing is working correctly.")
        print("✅ The Streamlit app should now work without errors.")
    else:
        print("\n⚠️ Some tests failed. Check the errors above.")
    
    return test1 and test2

if __name__ == "__main__":
    main()
