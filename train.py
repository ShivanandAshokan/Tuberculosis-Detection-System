#!/usr/bin/env python3
"""
Tuberculosis Detection Model Training Script
This script trains multiple CNN models for tuberculosis detection
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from models import train_all_models, TuberculosisModel
from data_preprocessing import main as preprocess_data
from eda import EDAAnalyzer
import warnings
warnings.filterwarnings('ignore')

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train Tuberculosis Detection Models')
    parser.add_argument('--model', type=str, choices=['resnet50', 'vgg16', 'efficientnet', 'all'], 
                       default='all', help='Model to train')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--skip-preprocessing', action='store_true', 
                       help='Skip data preprocessing if already done')
    parser.add_argument('--skip-eda', action='store_true', 
                       help='Skip EDA analysis')
    
    args = parser.parse_args()
    
    print("🫁 Tuberculosis Detection Model Training")
    print("="*50)
    
    # Step 1: Data Preprocessing
    if not args.skip_preprocessing:
        print("\n📊 Step 1: Data Preprocessing")
        print("-" * 30)
        try:
            preprocess_data()
            print("✅ Data preprocessing completed successfully!")
        except Exception as e:
            print(f"❌ Error in data preprocessing: {str(e)}")
            return
    else:
        print("⏭️ Skipping data preprocessing...")
    
    # Step 2: Exploratory Data Analysis
    if not args.skip_eda:
        print("\n📈 Step 2: Exploratory Data Analysis")
        print("-" * 30)
        try:
            analyzer = EDAAnalyzer()
            analyzer.analyze_dataset()
            print("✅ EDA analysis completed successfully!")
        except Exception as e:
            print(f"❌ Error in EDA analysis: {str(e)}")
            return
    else:
        print("⏭️ Skipping EDA analysis...")
    
    # Step 3: Model Training
    print("\n🤖 Step 3: Model Training")
    print("-" * 30)
    
    try:
        if args.model == 'all':
            # Train all models
            results, comparison_df = train_all_models()
            print("✅ All models trained successfully!")
            
            # Display results summary
            print("\n📊 Training Results Summary:")
            print(comparison_df.to_string(index=False))
            
        else:
            # Train specific model
            print(f"Training {args.model.upper()} model...")
            
            # Load preprocessed data
            X_train = np.load('X_train.npy')
            y_train = np.load('y_train.npy')
            X_val = np.load('X_val.npy')
            y_val = np.load('y_val.npy')
            X_test = np.load('X_test.npy')
            y_test = np.load('y_test.npy')
            
            # Convert labels to categorical
            from tensorflow.keras.utils import to_categorical
            y_train_cat = to_categorical(y_train, 2)
            y_val_cat = to_categorical(y_val, 2)
            y_test_cat = to_categorical(y_test, 2)
            
            # Create data generators
            from data_preprocessing import DataPreprocessor
            preprocessor = DataPreprocessor()
            train_gen, val_gen = preprocessor.create_data_generators(X_train, y_train, X_val, y_val)
            
            # Create and train model
            model = TuberculosisModel(args.model)
            model.model = model.create_model()
            model.compile_model(learning_rate=args.learning_rate)
            
            # Train model
            history = model.train_model(
                train_gen, val_gen, 
                epochs=args.epochs,
                model_path=f"models/{args.model}_best.h5"
            )
            
            # Evaluate model
            evaluation_results = model.evaluate_model(X_test, y_test_cat)
            
            # Plot training history
            model.plot_training_history()
            
            # Save model
            model.save_model(f"models/{args.model}_final.h5")
            
            print(f"✅ {args.model.upper()} model trained successfully!")
            print(f"Test Accuracy: {evaluation_results['test_accuracy']:.4f}")
            print(f"Test F1-Score: {evaluation_results['f1_score']:.4f}")
            print(f"Test AUC-Score: {evaluation_results['auc_score']:.4f}")
        
        print("\n🎉 Training completed successfully!")
        print("📁 Models saved in 'models/' directory")
        print("📊 Results saved as 'model_comparison_results.csv'")
        print("\n🚀 You can now run the Streamlit app with: streamlit run app.py")
        
    except Exception as e:
        print(f"❌ Error in model training: {str(e)}")
        return

if __name__ == "__main__":
    main()
