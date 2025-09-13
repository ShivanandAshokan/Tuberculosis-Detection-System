#!/usr/bin/env python3
"""
Quick training script for tuberculosis detection
This script runs the complete pipeline: preprocessing -> EDA -> training
"""

import os
import sys
import subprocess
import time

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n🔄 {description}")
    print(f"Command: {command}")
    print("-" * 50)
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully!")
        if result.stdout:
            print("Output:", result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error in {description}:")
        print(f"Return code: {e.returncode}")
        if e.stdout:
            print("Output:", e.stdout)
        if e.stderr:
            print("Error:", e.stderr)
        return False

def main():
    """Main function to run the complete pipeline"""
    print("🫁 Tuberculosis Detection - Complete Training Pipeline")
    print("=" * 60)
    
    # Check if dataset exists
    dataset_path = "Dataset of Tuberculosis Chest X-rays Images"
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found at: {dataset_path}")
        print("Please ensure the dataset is in the correct location.")
        return
    
    # Step 1: Data Preprocessing
    if not run_command("python data_preprocessing.py", "Data Preprocessing"):
        print("❌ Data preprocessing failed. Stopping pipeline.")
        return
    
    # Step 2: EDA Analysis
    if not run_command("python eda.py", "Exploratory Data Analysis"):
        print("❌ EDA analysis failed. Stopping pipeline.")
        return
    
    # Step 3: Model Training
    if not run_command("python train.py --model all --epochs 30", "Model Training"):
        print("❌ Model training failed. Stopping pipeline.")
        return
    
    # Step 4: Test Streamlit App
    print("\n🎉 Training pipeline completed successfully!")
    print("\n📊 Generated files:")
    print("- Preprocessed data: X_train.npy, y_train.npy, etc.")
    print("- EDA plots: class_distribution_analysis.png, etc.")
    print("- Trained models: models/resnet50_final.h5, etc.")
    print("- Results: model_comparison_results.csv")
    
    print("\n🚀 Next steps:")
    print("1. Run the Streamlit app: streamlit run app.py")
    print("2. Open your browser to: http://localhost:8501")
    print("3. Upload a chest X-ray image to test the system")
    
    # Ask if user wants to start Streamlit
    response = input("\n❓ Would you like to start the Streamlit app now? (y/n): ").lower().strip()
    if response in ['y', 'yes']:
        print("\n🌐 Starting Streamlit app...")
        print("The app will open in your browser at: http://localhost:8501")
        print("Press Ctrl+C to stop the app")
        try:
            subprocess.run("streamlit run app.py", shell=True)
        except KeyboardInterrupt:
            print("\n👋 Streamlit app stopped. Goodbye!")

if __name__ == "__main__":
    main()
