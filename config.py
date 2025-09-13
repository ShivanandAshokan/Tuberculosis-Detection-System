import os

# Dataset paths
DATASET_PATH = "Dataset of Tuberculosis Chest X-rays Images"
NORMAL_PATH = os.path.join(DATASET_PATH, "Normal Chest X-rays")
TB_PATH = os.path.join(DATASET_PATH, "TB Chest X-rays")

# Image parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001

# Data split
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# Model paths
MODEL_SAVE_PATH = "models"
BEST_MODEL_PATH = os.path.join(MODEL_SAVE_PATH, "best_model.h5")

# Streamlit config
STREAMLIT_TITLE = "Tuberculosis Detection System"
STREAMLIT_DESCRIPTION = "Upload a chest X-ray image to detect tuberculosis"
