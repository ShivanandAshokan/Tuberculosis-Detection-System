import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50, VGG16, EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from config import *

class TuberculosisModel:
    def __init__(self, model_name='resnet50'):
        self.model_name = model_name
        self.model = None
        self.history = None
        
    def create_resnet50_model(self, input_shape=(224, 224, 3), num_classes=2):
        """Create ResNet50 based model"""
        print("Creating ResNet50 model...")
        
        # Load pre-trained ResNet50
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom layers
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(512, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)
        x = Dense(256, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        predictions = Dense(num_classes, activation='softmax')(x)
        
        # Create model
        model = Model(inputs=base_model.input, outputs=predictions)
        
        return model
    
    def create_vgg16_model(self, input_shape=(224, 224, 3), num_classes=2):
        """Create VGG16 based model"""
        print("Creating VGG16 model...")
        
        # Load pre-trained VGG16
        base_model = VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom layers
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(512, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)
        x = Dense(256, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        predictions = Dense(num_classes, activation='softmax')(x)
        
        # Create model
        model = Model(inputs=base_model.input, outputs=predictions)
        
        return model
    
    def create_efficientnet_model(self, input_shape=(224, 224, 3), num_classes=2):
        """Create EfficientNetB0 based model"""
        print("Creating EfficientNetB0 model...")
        
        # Load pre-trained EfficientNetB0
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom layers
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(512, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)
        x = Dense(256, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        predictions = Dense(num_classes, activation='softmax')(x)
        
        # Create model
        model = Model(inputs=base_model.input, outputs=predictions)
        
        return model
    
    def create_model(self, input_shape=(224, 224, 3), num_classes=2):
        """Create model based on model_name"""
        if self.model_name == 'resnet50':
            return self.create_resnet50_model(input_shape, num_classes)
        elif self.model_name == 'vgg16':
            return self.create_vgg16_model(input_shape, num_classes)
        elif self.model_name == 'efficientnet':
            return self.create_efficientnet_model(input_shape, num_classes)
        else:
            raise ValueError(f"Unknown model: {self.model_name}")
    
    def compile_model(self, learning_rate=0.001):
        """Compile the model"""
        if self.model is None:
            raise ValueError("Model not created yet. Call create_model() first.")
        
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        print(f"Model compiled with learning rate: {learning_rate}")
    
    def get_callbacks(self, model_path):
        """Get training callbacks"""
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=model_path,
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train_model(self, train_generator, val_generator, epochs=50, model_path=None):
        """Train the model"""
        if self.model is None:
            raise ValueError("Model not created yet. Call create_model() first.")
        
        if model_path is None:
            model_path = f"models/{self.model_name}_best.h5"
        
        # Create models directory if it doesn't exist
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # Get callbacks
        callbacks = self.get_callbacks(model_path)
        
        print(f"Training {self.model_name} model...")
        print(f"Model will be saved to: {model_path}")
        
        # Train the model
        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        # Load best model
        self.model.load_weights(model_path)
        
        print(f"Training completed! Best model saved to: {model_path}")
        
        return self.history
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate the model on test data"""
        if self.model is None:
            raise ValueError("Model not created yet. Call create_model() first.")
        
        print(f"Evaluating {self.model_name} model...")
        
        # Convert labels to categorical if needed
        if len(y_test.shape) == 1:
            y_test_cat = to_categorical(y_test, 2)
        else:
            y_test_cat = y_test
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test_cat, axis=1) if len(y_test_cat.shape) > 1 else y_test
        
        # Calculate metrics
        test_loss, test_accuracy, test_precision, test_recall = self.model.evaluate(
            X_test, y_test_cat, verbose=0
        )
        
        # Additional metrics
        f1_score = 2 * (test_precision * test_recall) / (test_precision + test_recall)
        auc_score = roc_auc_score(y_true_classes, y_pred[:, 1])
        
        # Print results
        print(f"\n{self.model_name.upper()} MODEL EVALUATION RESULTS:")
        print("="*50)
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Precision: {test_precision:.4f}")
        print(f"Test Recall: {test_recall:.4f}")
        print(f"F1-Score: {f1_score:.4f}")
        print(f"AUC-Score: {auc_score:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_true_classes, y_pred_classes, 
                                  target_names=['Normal', 'Tuberculosis']))
        
        # Confusion matrix
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        
        # Plot confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Normal', 'Tuberculosis'],
                   yticklabels=['Normal', 'Tuberculosis'])
        plt.title(f'{self.model_name.upper()} - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(f'{self.model_name}_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true_classes, y_pred[:, 1])
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'{self.model_name.upper()} - ROC Curve')
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(f'{self.model_name}_roc_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'test_precision': test_precision,
            'test_recall': test_recall,
            'f1_score': f1_score,
            'auc_score': auc_score,
            'confusion_matrix': cm,
            'classification_report': classification_report(y_true_classes, y_pred_classes, 
                                                         target_names=['Normal', 'Tuberculosis'])
        }
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            raise ValueError("No training history available. Train the model first.")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title(f'{self.model_name.upper()} - Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title(f'{self.model_name.upper()} - Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision
        axes[1, 0].plot(self.history.history['precision'], label='Training Precision')
        axes[1, 0].plot(self.history.history['val_precision'], label='Validation Precision')
        axes[1, 0].set_title(f'{self.model_name.upper()} - Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Recall
        axes[1, 1].plot(self.history.history['recall'], label='Training Recall')
        axes[1, 1].plot(self.history.history['val_recall'], label='Validation Recall')
        axes[1, 1].set_title(f'{self.model_name.upper()} - Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(f'{self.model_name}_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filepath):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("Model not created yet. Call create_model() first.")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        print(f"Model saved to: {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model"""
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from: {filepath}")

def train_all_models():
    """Train all three models and compare their performance"""
    print("Starting training of all models...")
    
    # Load preprocessed data
    try:
        X_train = np.load('X_train.npy')
        y_train = np.load('y_train.npy')
        X_val = np.load('X_val.npy')
        y_val = np.load('y_val.npy')
        X_test = np.load('X_test.npy')
        y_test = np.load('y_test.npy')
        print("Preprocessed data loaded successfully!")
    except FileNotFoundError:
        print("Preprocessed data not found. Running data preprocessing first...")
        from data_preprocessing import main as preprocess_main
        (X_train, y_train), (X_val, y_val), (X_test, y_test), train_gen, val_gen = preprocess_main()
    
    # Convert labels to categorical
    y_train_cat = to_categorical(y_train, 2)
    y_val_cat = to_categorical(y_val, 2)
    y_test_cat = to_categorical(y_test, 2)
    
    # Create data generators
    from data_preprocessing import DataPreprocessor
    preprocessor = DataPreprocessor()
    train_gen, val_gen = preprocessor.create_data_generators(X_train, y_train, X_val, y_val)
    
    # Models to train
    models = ['resnet50', 'vgg16', 'efficientnet']
    results = {}
    
    for model_name in models:
        print(f"\n{'='*60}")
        print(f"TRAINING {model_name.upper()} MODEL")
        print(f"{'='*60}")
        
        # Create and train model
        model = TuberculosisModel(model_name)
        model.model = model.create_model()
        model.compile_model(learning_rate=LEARNING_RATE)
        
        # Train model
        history = model.train_model(
            train_gen, val_gen, 
            epochs=EPOCHS,
            model_path=f"models/{model_name}_best.h5"
        )
        
        # Evaluate model
        evaluation_results = model.evaluate_model(X_test, y_test_cat)
        results[model_name] = evaluation_results
        
        # Plot training history
        model.plot_training_history()
        
        # Save model
        model.save_model(f"models/{model_name}_final.h5")
    
    # Compare models
    print(f"\n{'='*60}")
    print("MODEL COMPARISON RESULTS")
    print(f"{'='*60}")
    
    comparison_df = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': [results[model]['test_accuracy'] for model in results.keys()],
        'Precision': [results[model]['test_precision'] for model in results.keys()],
        'Recall': [results[model]['test_recall'] for model in results.keys()],
        'F1-Score': [results[model]['f1_score'] for model in results.keys()],
        'AUC-Score': [results[model]['auc_score'] for model in results.keys()]
    })
    
    print(comparison_df.to_string(index=False))
    
    # Find best model
    best_model = comparison_df.loc[comparison_df['Accuracy'].idxmax(), 'Model']
    print(f"\nBest performing model: {best_model.upper()}")
    print(f"Best accuracy: {comparison_df.loc[comparison_df['Accuracy'].idxmax(), 'Accuracy']:.4f}")
    
    # Save comparison results
    comparison_df.to_csv('model_comparison_results.csv', index=False)
    print("\nModel comparison results saved to 'model_comparison_results.csv'")
    
    return results, comparison_df

if __name__ == "__main__":
    train_all_models()
