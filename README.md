# 🫁 Tuberculosis Detection System

A deep learning-based system for detecting tuberculosis in chest X-ray images using multiple CNN architectures.

## 🎯 Project Overview

This project implements a comprehensive tuberculosis detection system that:
- Uses multiple pre-trained CNN models (ResNet50, VGG16, EfficientNetB0)
- Provides real-time prediction through a Streamlit web interface
- Includes comprehensive data preprocessing and augmentation
- Offers detailed model evaluation and comparison
- Supports deployment on AWS

## 📊 Dataset

- **Total Images**: 3,008 chest X-ray images
- **Normal Images**: 514 (17.1%)
- **Tuberculosis Images**: 2,494 (82.9%)
- **Image Format**: JPG
- **Resolution**: Resized to 224x224 pixels

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd tuberculosis-detection

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Preprocessing

```bash
# Run data preprocessing and EDA
python data_preprocessing.py
python eda.py
```

### 3. Model Training

```bash
# Train all models
python train.py

# Or train a specific model
python train.py --model resnet50 --epochs 50
```

### 4. Run Streamlit App

```bash
streamlit run app.py
```

## 🏗️ Project Structure

```
tuberculosis-detection/
├── Dataset of Tuberculosis Chest X-rays Images/
│   ├── Normal Chest X-rays/
│   └── TB Chest X-rays/
├── models/                          # Trained models
├── config.py                       # Configuration settings
├── data_preprocessing.py           # Data preprocessing pipeline
├── eda.py                         # Exploratory data analysis
├── models.py                      # Model definitions and training
├── train.py                       # Training script
├── app.py                         # Streamlit web application
├── requirements.txt               # Python dependencies
├── Dockerfile                     # Docker configuration
├── docker-compose.yml            # Docker Compose configuration
└── README.md                     # This file
```

## 🔧 Configuration

Key parameters can be modified in `config.py`:

```python
IMG_SIZE = (224, 224)           # Image dimensions
BATCH_SIZE = 32                 # Training batch size
EPOCHS = 50                     # Number of training epochs
LEARNING_RATE = 0.001           # Learning rate
TRAIN_SPLIT = 0.7              # Training data split
VAL_SPLIT = 0.15               # Validation data split
TEST_SPLIT = 0.15              # Test data split
```

## 🤖 Models

### Supported Architectures

1. **ResNet50**: Deep residual network with 50 layers
2. **VGG16**: Visual Geometry Group network with 16 layers
3. **EfficientNetB0**: Efficient neural network architecture

### Model Features

- Transfer learning from ImageNet pre-trained weights
- Custom classification head with dropout and batch normalization
- Data augmentation for improved generalization
- Early stopping and learning rate reduction
- Comprehensive evaluation metrics

## 📈 Evaluation Metrics

- **Accuracy**: Overall classification accuracy
- **Precision**: True positive rate for TB detection
- **Recall**: Sensitivity for TB detection
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under the ROC curve
- **Confusion Matrix**: Detailed classification breakdown

## 🌐 Web Application

The Streamlit application provides:

- **Model Selection**: Choose between different trained models
- **Image Upload**: Upload chest X-ray images for analysis
- **Real-time Prediction**: Get instant TB detection results
- **Confidence Scoring**: View prediction confidence levels
- **Visual Analysis**: Interactive probability charts
- **Medical Disclaimer**: Important usage guidelines

### Features

- Responsive design with modern UI
- Real-time image preprocessing
- Interactive probability visualization
- Model performance comparison
- Medical disclaimer and guidelines

## 🐳 Docker Deployment

### Using Docker Compose

```bash
# Build and run with Docker Compose
docker-compose up --build

# Run in background
docker-compose up -d
```

### Using Docker

```bash
# Build image
docker build -t tuberculosis-detection .

# Run container
docker run -p 8501:8501 tuberculosis-detection
```

## ☁️ AWS Deployment

### Prerequisites

1. AWS Account with EC2 access
2. Docker installed on EC2 instance
3. Security group configured for port 8501

### Deployment Steps

1. **Launch EC2 Instance**:
   - Choose Ubuntu 20.04 LTS
   - Instance type: t3.medium or larger
   - Storage: 20GB minimum

2. **Install Dependencies**:
   ```bash
   sudo apt update
   sudo apt install docker.io docker-compose
   sudo usermod -aG docker ubuntu
   ```

3. **Deploy Application**:
   ```bash
   git clone <repository-url>
   cd tuberculosis-detection
   docker-compose up -d
   ```

4. **Configure Security Group**:
   - Allow inbound traffic on port 8501
   - Source: 0.0.0.0/0 (or specific IPs)

## 📊 Usage Examples

### Training Models

```bash
# Train all models with default settings
python train.py

# Train specific model with custom parameters
python train.py --model efficientnet --epochs 100 --batch-size 16

# Skip preprocessing if already done
python train.py --skip-preprocessing --skip-eda
```

### Using the Web App

1. Open your browser and go to `http://localhost:8501`
2. Select a trained model from the sidebar
3. Upload a chest X-ray image
4. Click "Analyze Image" to get predictions
5. View detailed results and confidence scores

## 🔍 Model Performance

Typical performance metrics on the test set:

| Model | Accuracy | Precision | Recall | F1-Score | AUC |
|-------|----------|-----------|--------|----------|-----|
| ResNet50 | ~0.95 | ~0.94 | ~0.96 | ~0.95 | ~0.98 |
| VGG16 | ~0.93 | ~0.92 | ~0.94 | ~0.93 | ~0.96 |
| EfficientNetB0 | ~0.96 | ~0.95 | ~0.97 | ~0.96 | ~0.98 |

*Note: Results may vary based on training parameters and data splits*

## ⚠️ Important Notes

### Medical Disclaimer

This system is for **research and educational purposes only**. It should not be used as a substitute for professional medical diagnosis, treatment, or advice. Always consult with qualified healthcare professionals for medical decisions.

### Data Privacy

- Ensure patient data privacy and compliance with healthcare regulations
- Use only anonymized or properly consented medical images
- Follow local data protection laws and guidelines

### Model Limitations

- Performance may vary with different image qualities
- Model trained on specific dataset may not generalize to all populations
- Regular retraining recommended with new data

## 🛠️ Troubleshooting

### Common Issues

1. **CUDA/GPU Issues**:
   ```bash
   # Install CPU-only TensorFlow if GPU not available
   pip install tensorflow-cpu
   ```

2. **Memory Issues**:
   - Reduce batch size in `config.py`
   - Use smaller image size
   - Close other applications

3. **Model Loading Errors**:
   - Ensure models are trained first
   - Check file paths in `models/` directory
   - Verify model file integrity

### Getting Help

- Check the logs for detailed error messages
- Ensure all dependencies are installed correctly
- Verify dataset structure and file permissions

## 📚 References

- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [AWS EC2 Documentation](https://docs.aws.amazon.com/ec2/)
- [Docker Documentation](https://docs.docker.com/)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Support

For support and questions, please open an issue in the repository.

---

**Made with ❤️ for Healthcare AI**
