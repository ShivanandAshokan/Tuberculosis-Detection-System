import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

def load_and_preprocess_data():
    """Load and preprocess the dataset"""
    print("Loading dataset...")
    
    dataset_path = "Dataset of Tuberculosis Chest X-rays Images"
    normal_path = os.path.join(dataset_path, "Normal Chest X-rays")
    tb_path = os.path.join(dataset_path, "TB Chest X-rays")
    
    if not os.path.exists(normal_path) or not os.path.exists(tb_path):
        print("❌ Dataset not found!")
        return None, None
    
    images = []
    labels = []
    
    # Load normal images
    normal_files = [f for f in os.listdir(normal_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"Loading {len(normal_files)} normal images...")
    
    for i, file in enumerate(normal_files):
        if i % 100 == 0:
            print(f"Processing normal image {i}/{len(normal_files)}")
        
        img_path = os.path.join(normal_path, file)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (224, 224))
            images.append(img)
            labels.append(0)  # 0 for normal
    
    # Load TB images
    tb_files = [f for f in os.listdir(tb_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"Loading {len(tb_files)} TB images...")
    
    for i, file in enumerate(tb_files):
        if i % 100 == 0:
            print(f"Processing TB image {i}/{len(tb_files)}")
        
        img_path = os.path.join(tb_path, file)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (224, 224))
            images.append(img)
            labels.append(1)  # 1 for TB
    
    images = np.array(images)
    labels = np.array(labels)
    
    print(f"Dataset loaded: {len(images)} images")
    print(f"Normal images: {np.sum(labels == 0)}")
    print(f"TB images: {np.sum(labels == 1)}")
    
    return images, labels

def extract_features(images):
    """Extract features from images"""
    print("Extracting features...")
    
    features = []
    for i, img in enumerate(images):
        if i % 100 == 0:
            print(f"Extracting features {i}/{len(images)}")
        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # Resize to smaller size for feature extraction
        gray = cv2.resize(gray, (64, 64))
        
        # Extract basic features
        img_features = []
        
        # Statistical features
        img_features.append(np.mean(gray))
        img_features.append(np.std(gray))
        img_features.append(np.var(gray))
        img_features.append(np.median(gray))
        
        # Histogram features
        hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
        img_features.extend(hist.flatten())
        
        # Texture features
        img_features.append(np.sum(gray > np.mean(gray)))
        
        # Edge features
        edges = cv2.Canny(gray, 50, 150)
        img_features.append(np.sum(edges > 0))
        
        # Gradient features
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        img_features.append(np.mean(np.sqrt(grad_x**2 + grad_y**2)))
        
        features.append(img_features)
    
    return np.array(features)

def visualize_data(images, labels):
    """Visualize the dataset"""
    print("Creating visualizations...")
    
    # Class distribution
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    unique, counts = np.unique(labels, return_counts=True)
    class_names = ['Normal', 'Tuberculosis']
    bars = plt.bar(class_names, counts, color=['skyblue', 'lightcoral'])
    plt.title('Class Distribution')
    plt.ylabel('Number of Images')
    
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
                str(count), ha='center', va='bottom')
    
    plt.subplot(1, 2, 2)
    plt.pie(counts, labels=class_names, autopct='%1.1f%%', startangle=90)
    plt.title('Class Distribution (Percentage)')
    
    plt.tight_layout()
    plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Sample images
    plt.figure(figsize=(15, 8))
    
    # Get sample images
    normal_indices = np.where(labels == 0)[0][:4]
    tb_indices = np.where(labels == 1)[0][:4]
    
    for i, idx in enumerate(normal_indices):
        plt.subplot(2, 4, i + 1)
        plt.imshow(images[idx])
        plt.title('Normal')
        plt.axis('off')
    
    for i, idx in enumerate(tb_indices):
        plt.subplot(2, 4, i + 5)
        plt.imshow(images[idx])
        plt.title('Tuberculosis')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('sample_images.png', dpi=300, bbox_inches='tight')
    plt.show()

def train_simple_model(X, y):
    """Train a simple Random Forest model"""
    print("Training Random Forest model...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Tuberculosis']))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
               xticklabels=['Normal', 'Tuberculosis'],
               yticklabels=['Normal', 'Tuberculosis'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save model
    joblib.dump(model, 'simple_model.pkl')
    print("Model saved as 'simple_model.pkl'")
    
    return model, accuracy

def main():
    """Main function"""
    print("🫁 Simple Tuberculosis Detection - Data Processing")
    print("=" * 50)
    
    # Load data
    images, labels = load_and_preprocess_data()
    if images is None:
        return
    
    # Visualize data
    visualize_data(images, labels)
    
    # Extract features
    features = extract_features(images)
    print(f"Feature shape: {features.shape}")
    
    # Train model
    model, accuracy = train_simple_model(features, labels)
    
    print(f"\n✅ Processing completed!")
    print(f"📊 Final accuracy: {accuracy:.4f}")
    print("📁 Generated files:")
    print("- class_distribution.png")
    print("- sample_images.png")
    print("- confusion_matrix.png")
    print("- simple_model.pkl")

if __name__ == "__main__":
    main()
