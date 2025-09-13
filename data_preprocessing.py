import os
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import seaborn as sns
from config import *

class DataPreprocessor:
    def __init__(self):
        self.img_size = IMG_SIZE
        self.batch_size = BATCH_SIZE
        
    def load_and_preprocess_data(self):
        """Load and preprocess the dataset"""
        print("Loading dataset...")
        
        # Load images and labels
        images = []
        labels = []
        
        # Load normal images
        normal_files = os.listdir(NORMAL_PATH)
        print(f"Loading {len(normal_files)} normal images...")
        for file in normal_files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(NORMAL_PATH, file)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, self.img_size)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    images.append(img)
                    labels.append(0)  # 0 for normal
        
        # Load TB images
        tb_files = os.listdir(TB_PATH)
        print(f"Loading {len(tb_files)} TB images...")
        for file in tb_files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(TB_PATH, file)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, self.img_size)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    images.append(img)
                    labels.append(1)  # 1 for TB
        
        # Convert to numpy arrays
        images = np.array(images, dtype=np.float32)
        labels = np.array(labels)
        
        # Normalize pixel values
        images = images / 255.0
        
        print(f"Dataset loaded: {len(images)} images")
        print(f"Normal images: {np.sum(labels == 0)}")
        print(f"TB images: {np.sum(labels == 1)}")
        
        return images, labels
    
    def split_data(self, images, labels):
        """Split data into train, validation, and test sets"""
        print("Splitting dataset...")
        
        # First split: train + val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            images, labels, test_size=TEST_SPLIT, random_state=42, stratify=labels
        )
        
        # Second split: train vs val
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=VAL_SPLIT/(TRAIN_SPLIT + VAL_SPLIT), 
            random_state=42, stratify=y_temp
        )
        
        print(f"Train set: {len(X_train)} images")
        print(f"Validation set: {len(X_val)} images")
        print(f"Test set: {len(X_test)} images")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def create_data_generators(self, X_train, y_train, X_val, y_val):
        """Create data generators with augmentation"""
        print("Creating data generators...")
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            shear_range=0.2,
            fill_mode='nearest'
        )
        
        # No augmentation for validation
        val_datagen = ImageDataGenerator()
        
        # Create generators
        train_generator = train_datagen.flow(
            X_train, y_train, batch_size=self.batch_size
        )
        
        val_generator = val_datagen.flow(
            X_val, y_val, batch_size=self.batch_size
        )
        
        return train_generator, val_generator
    
    def visualize_data_distribution(self, labels):
        """Visualize class distribution"""
        plt.figure(figsize=(10, 6))
        
        # Count labels
        unique, counts = np.unique(labels, return_counts=True)
        class_names = ['Normal', 'Tuberculosis']
        
        # Create bar plot
        plt.subplot(1, 2, 1)
        bars = plt.bar(class_names, counts, color=['skyblue', 'lightcoral'])
        plt.title('Class Distribution')
        plt.ylabel('Number of Images')
        
        # Add count labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
                    str(count), ha='center', va='bottom')
        
        # Create pie chart
        plt.subplot(1, 2, 2)
        plt.pie(counts, labels=class_names, autopct='%1.1f%%', startangle=90)
        plt.title('Class Distribution (Percentage)')
        
        plt.tight_layout()
        plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return counts
    
    def visualize_sample_images(self, images, labels, num_samples=8):
        """Visualize sample images from each class"""
        fig, axes = plt.subplots(2, 4, figsize=(15, 8))
        axes = axes.ravel()
        
        # Get indices for each class
        normal_indices = np.where(labels == 0)[0]
        tb_indices = np.where(labels == 1)[0]
        
        # Sample images
        normal_samples = np.random.choice(normal_indices, 4, replace=False)
        tb_samples = np.random.choice(tb_indices, 4, replace=False)
        
        all_samples = np.concatenate([normal_samples, tb_samples])
        
        for i, idx in enumerate(all_samples):
            axes[i].imshow(images[idx])
            axes[i].set_title(f"{'Normal' if labels[idx] == 0 else 'Tuberculosis'}")
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig('sample_images.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """Main function to run data preprocessing"""
    preprocessor = DataPreprocessor()
    
    # Load and preprocess data
    images, labels = preprocessor.load_and_preprocess_data()
    
    # Visualize data
    preprocessor.visualize_data_distribution(labels)
    preprocessor.visualize_sample_images(images, labels)
    
    # Split data
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.split_data(images, labels)
    
    # Create data generators
    train_gen, val_gen = preprocessor.create_data_generators(X_train, y_train, X_val, y_val)
    
    # Save preprocessed data
    np.save('X_train.npy', X_train)
    np.save('y_train.npy', y_train)
    np.save('X_val.npy', X_val)
    np.save('y_val.npy', y_val)
    np.save('X_test.npy', X_test)
    np.save('y_test.npy', y_test)
    
    print("Data preprocessing completed and saved!")
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), train_gen, val_gen

if __name__ == "__main__":
    main()
