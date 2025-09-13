#!/usr/bin/env python3
"""
Setup script for Tuberculosis Detection System
"""

import os
import sys
import subprocess
import platform

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error in {description}: {e}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    print("🐍 Checking Python version...")
    
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} is not compatible")
        print("Please use Python 3.8 or higher")
        return False

def install_dependencies():
    """Install required dependencies"""
    print("📦 Installing dependencies...")
    
    # Check if requirements.txt exists
    if not os.path.exists('requirements.txt'):
        print("❌ requirements.txt not found!")
        return False
    
    # Install dependencies
    if not run_command("pip install -r requirements.txt", "Installing Python packages"):
        print("❌ Failed to install dependencies")
        return False
    
    return True

def create_directories():
    """Create necessary directories"""
    print("📁 Creating directories...")
    
    directories = [
        'models',
        'results',
        'plots'
    ]
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✅ Created directory: {directory}")
        else:
            print(f"✅ Directory already exists: {directory}")
    
    return True

def check_dataset():
    """Check if dataset is present"""
    print("📊 Checking dataset...")
    
    dataset_path = "Dataset of Tuberculosis Chest X-rays Images"
    normal_path = os.path.join(dataset_path, "Normal Chest X-rays")
    tb_path = os.path.join(dataset_path, "TB Chest X-rays")
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found at: {dataset_path}")
        print("Please ensure the dataset is in the correct location.")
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
    
    return True

def run_tests():
    """Run system tests"""
    print("🧪 Running system tests...")
    
    if not run_command("python test_system.py", "Running system tests"):
        print("❌ System tests failed")
        return False
    
    return True

def main():
    """Main setup function"""
    print("🫁 Tuberculosis Detection System - Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Install dependencies
    if not install_dependencies():
        return False
    
    # Create directories
    if not create_directories():
        return False
    
    # Check dataset
    if not check_dataset():
        return False
    
    # Run tests
    if not run_tests():
        print("⚠️ Some tests failed, but setup can continue")
    
    print("\n🎉 Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Run training: python run_training.py")
    print("2. Or start app directly: streamlit run app.py")
    print("3. Open browser to: http://localhost:8501")
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n✅ Setup completed successfully!")
    else:
        print("\n❌ Setup failed. Please check the errors above.")
        sys.exit(1)
