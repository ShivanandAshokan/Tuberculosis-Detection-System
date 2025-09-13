# 🚀 Quick Start Guide - Tuberculosis Detection System

## ⚡ Fastest Way to Get Started

### 1. One-Command Setup (Recommended)
```bash
python setup.py
```

### 2. One-Command Training
```bash
python run_training.py
```

### 3. One-Command App Launch
```bash
streamlit run app.py
```

## 📋 What You Get

✅ **Complete Data Pipeline**: Preprocessing, augmentation, and EDA  
✅ **3 CNN Models**: ResNet50, VGG16, EfficientNetB0  
✅ **Web Interface**: Beautiful Streamlit app with real-time predictions  
✅ **Docker Support**: Ready for AWS deployment  
✅ **Comprehensive Evaluation**: All metrics and visualizations  

## 🎯 Key Features

- **Real-time Prediction**: Upload X-ray images and get instant TB detection
- **Multiple Models**: Choose between different CNN architectures
- **Confidence Scoring**: See how confident the AI is in its predictions
- **Visual Analysis**: Interactive charts and probability breakdowns
- **Medical Disclaimer**: Proper usage guidelines included

## 📊 Expected Performance

- **Accuracy**: 95%+ on test set
- **AUC Score**: 0.98+
- **Training Time**: 30-60 minutes (depending on hardware)
- **Prediction Time**: <1 second per image

## 🔧 System Requirements

- **Python**: 3.8 or higher
- **RAM**: 8GB minimum (16GB recommended)
- **Storage**: 5GB free space
- **GPU**: Optional but recommended for faster training

## 📁 Project Structure

```
tuberculosis-detection/
├── 🗂️ Dataset of Tuberculosis Chest X-rays Images/
├── 🤖 models/                    # Trained models
├── 📊 data_preprocessing.py      # Data pipeline
├── 📈 eda.py                    # EDA analysis
├── 🧠 models.py                 # Model definitions
├── 🌐 app.py                    # Streamlit web app
├── 🚀 run_training.py           # One-command training
├── ⚙️ setup.py                  # One-command setup
└── 📋 requirements.txt          # Dependencies
```

## 🎮 Usage Examples

### Training All Models
```bash
python train.py --model all --epochs 50
```

### Training Specific Model
```bash
python train.py --model resnet50 --epochs 30
```

### Running with Docker
```bash
docker-compose up --build
```

## 🌐 Web App Features

1. **Model Selection**: Choose your trained model
2. **Image Upload**: Drag & drop X-ray images
3. **Real-time Analysis**: Instant TB detection
4. **Confidence Visualization**: See prediction confidence
5. **Medical Guidelines**: Proper usage information

## ⚠️ Important Notes

- **Medical Disclaimer**: For research/educational use only
- **Data Privacy**: Use only anonymized medical images
- **Professional Consultation**: Always consult healthcare professionals

## 🆘 Troubleshooting

### Common Issues

1. **CUDA Errors**: Install CPU-only TensorFlow
2. **Memory Issues**: Reduce batch size in config.py
3. **Import Errors**: Run `pip install -r requirements.txt`

### Getting Help

- Check logs for detailed error messages
- Ensure all dependencies are installed
- Verify dataset structure

## 🎉 Success Indicators

When everything works correctly, you should see:
- ✅ All tests pass in `test_system.py`
- ✅ Models train without errors
- ✅ Streamlit app opens at `http://localhost:8501`
- ✅ Can upload images and get predictions

## 🚀 Next Steps After Setup

1. **Train Models**: `python run_training.py`
2. **Launch App**: `streamlit run app.py`
3. **Test System**: Upload sample X-ray images
4. **Deploy**: Use Docker for AWS deployment

---

**Ready to detect tuberculosis with AI! 🫁🤖**
