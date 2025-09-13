import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import os
from collections import Counter
from data_preprocessing import DataPreprocessor

class EDAAnalyzer:
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        
    def analyze_dataset(self):
        """Comprehensive EDA analysis"""
        print("Starting Exploratory Data Analysis...")
        
        # Load data
        images, labels = self.preprocessor.load_and_preprocess_data()
        
        # Basic dataset information
        self.basic_info(images, labels)
        
        # Image statistics
        self.image_statistics(images)
        
        # Class distribution analysis
        self.class_distribution_analysis(labels)
        
        # Image quality analysis
        self.image_quality_analysis(images, labels)
        
        # Pixel intensity analysis
        self.pixel_intensity_analysis(images, labels)
        
        # Correlation analysis
        self.correlation_analysis(images, labels)
        
        print("EDA completed! Check generated plots.")
    
    def basic_info(self, images, labels):
        """Display basic dataset information"""
        print("\n" + "="*50)
        print("BASIC DATASET INFORMATION")
        print("="*50)
        print(f"Total number of images: {len(images)}")
        print(f"Image shape: {images.shape}")
        print(f"Data type: {images.dtype}")
        print(f"Memory usage: {images.nbytes / (1024**2):.2f} MB")
        print(f"Number of classes: {len(np.unique(labels))}")
        print(f"Class labels: {np.unique(labels)}")
        
        # Class distribution
        unique, counts = np.unique(labels, return_counts=True)
        for label, count in zip(unique, counts):
            class_name = "Normal" if label == 0 else "Tuberculosis"
            print(f"{class_name}: {count} images ({count/len(labels)*100:.1f}%)")
    
    def image_statistics(self, images):
        """Analyze image statistics"""
        print("\n" + "="*50)
        print("IMAGE STATISTICS")
        print("="*50)
        
        # Calculate statistics
        mean_pixel = np.mean(images)
        std_pixel = np.std(images)
        min_pixel = np.min(images)
        max_pixel = np.max(images)
        
        print(f"Mean pixel value: {mean_pixel:.4f}")
        print(f"Standard deviation: {std_pixel:.4f}")
        print(f"Min pixel value: {min_pixel:.4f}")
        print(f"Max pixel value: {max_pixel:.4f}")
        
        # Per-channel statistics
        print("\nPer-channel statistics:")
        for i, channel in enumerate(['Red', 'Green', 'Blue']):
            channel_mean = np.mean(images[:, :, :, i])
            channel_std = np.std(images[:, :, :, i])
            print(f"{channel} channel - Mean: {channel_mean:.4f}, Std: {channel_std:.4f}")
    
    def class_distribution_analysis(self, labels):
        """Detailed class distribution analysis"""
        print("\n" + "="*50)
        print("CLASS DISTRIBUTION ANALYSIS")
        print("="*50)
        
        # Count classes
        unique, counts = np.unique(labels, return_counts=True)
        class_names = ['Normal', 'Tuberculosis']
        
        # Create comprehensive visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Bar plot
        axes[0, 0].bar(class_names, counts, color=['skyblue', 'lightcoral'])
        axes[0, 0].set_title('Class Distribution (Count)', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylabel('Number of Images')
        for i, count in enumerate(counts):
            axes[0, 0].text(i, count + 10, str(count), ha='center', va='bottom', fontweight='bold')
        
        # Pie chart
        axes[0, 1].pie(counts, labels=class_names, autopct='%1.1f%%', startangle=90,
                      colors=['skyblue', 'lightcoral'])
        axes[0, 1].set_title('Class Distribution (Percentage)', fontsize=14, fontweight='bold')
        
        # Horizontal bar plot
        axes[1, 0].barh(class_names, counts, color=['skyblue', 'lightcoral'])
        axes[1, 0].set_title('Class Distribution (Horizontal)', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Number of Images')
        
        # Class imbalance ratio
        imbalance_ratio = max(counts) / min(counts)
        axes[1, 1].text(0.5, 0.7, f'Class Imbalance Ratio: {imbalance_ratio:.2f}', 
                       ha='center', va='center', fontsize=16, fontweight='bold',
                       transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.5, 0.5, f'Majority Class: {max(counts)} images', 
                       ha='center', va='center', fontsize=12,
                       transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.5, 0.3, f'Minority Class: {min(counts)} images', 
                       ha='center', va='center', fontsize=12,
                       transform=axes[1, 1].transAxes)
        axes[1, 1].set_xlim(0, 1)
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig('class_distribution_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Class imbalance ratio: {imbalance_ratio:.2f}")
        print(f"Majority class: {max(counts)} images")
        print(f"Minority class: {min(counts)} images")
    
    def image_quality_analysis(self, images, labels):
        """Analyze image quality metrics"""
        print("\n" + "="*50)
        print("IMAGE QUALITY ANALYSIS")
        print("="*50)
        
        # Calculate quality metrics
        brightness = np.mean(images, axis=(1, 2, 3))
        contrast = np.std(images, axis=(1, 2, 3))
        
        # Create quality analysis plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Brightness distribution
        axes[0, 0].hist(brightness, bins=50, alpha=0.7, color='skyblue')
        axes[0, 0].set_title('Brightness Distribution', fontweight='bold')
        axes[0, 0].set_xlabel('Mean Pixel Value')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].axvline(np.mean(brightness), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(brightness):.3f}')
        axes[0, 0].legend()
        
        # Contrast distribution
        axes[0, 1].hist(contrast, bins=50, alpha=0.7, color='lightcoral')
        axes[0, 1].set_title('Contrast Distribution', fontweight='bold')
        axes[0, 1].set_xlabel('Standard Deviation')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].axvline(np.mean(contrast), color='red', linestyle='--',
                          label=f'Mean: {np.mean(contrast):.3f}')
        axes[0, 1].legend()
        
        # Brightness by class
        normal_brightness = brightness[labels == 0]
        tb_brightness = brightness[labels == 1]
        
        axes[1, 0].hist(normal_brightness, bins=30, alpha=0.7, label='Normal', color='skyblue')
        axes[1, 0].hist(tb_brightness, bins=30, alpha=0.7, label='Tuberculosis', color='lightcoral')
        axes[1, 0].set_title('Brightness by Class', fontweight='bold')
        axes[1, 0].set_xlabel('Mean Pixel Value')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()
        
        # Contrast by class
        normal_contrast = contrast[labels == 0]
        tb_contrast = contrast[labels == 1]
        
        axes[1, 1].hist(normal_contrast, bins=30, alpha=0.7, label='Normal', color='skyblue')
        axes[1, 1].hist(tb_contrast, bins=30, alpha=0.7, label='Tuberculosis', color='lightcoral')
        axes[1, 1].set_title('Contrast by Class', fontweight='bold')
        axes[1, 1].set_xlabel('Standard Deviation')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('image_quality_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print statistics
        print(f"Overall brightness - Mean: {np.mean(brightness):.4f}, Std: {np.std(brightness):.4f}")
        print(f"Overall contrast - Mean: {np.mean(contrast):.4f}, Std: {np.std(contrast):.4f}")
        print(f"Normal brightness - Mean: {np.mean(normal_brightness):.4f}, Std: {np.std(normal_brightness):.4f}")
        print(f"TB brightness - Mean: {np.mean(tb_brightness):.4f}, Std: {np.std(tb_brightness):.4f}")
    
    def pixel_intensity_analysis(self, images, labels):
        """Analyze pixel intensity distributions"""
        print("\n" + "="*50)
        print("PIXEL INTENSITY ANALYSIS")
        print("="*50)
        
        # Sample images for analysis
        normal_indices = np.where(labels == 0)[0][:100]  # Sample 100 normal images
        tb_indices = np.where(labels == 1)[0][:100]      # Sample 100 TB images
        
        normal_pixels = images[normal_indices].flatten()
        tb_pixels = images[tb_indices].flatten()
        
        # Create pixel intensity plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Overall pixel distribution
        axes[0, 0].hist(images.flatten(), bins=100, alpha=0.7, color='gray')
        axes[0, 0].set_title('Overall Pixel Intensity Distribution', fontweight='bold')
        axes[0, 0].set_xlabel('Pixel Value')
        axes[0, 0].set_ylabel('Frequency')
        
        # Normal vs TB pixel distribution
        axes[0, 1].hist(normal_pixels, bins=100, alpha=0.7, label='Normal', color='skyblue')
        axes[0, 1].hist(tb_pixels, bins=100, alpha=0.7, label='Tuberculosis', color='lightcoral')
        axes[0, 1].set_title('Pixel Intensity by Class', fontweight='bold')
        axes[0, 1].set_xlabel('Pixel Value')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        
        # Box plot comparison
        data_to_plot = [normal_pixels, tb_pixels]
        axes[1, 0].boxplot(data_to_plot, labels=['Normal', 'Tuberculosis'])
        axes[1, 0].set_title('Pixel Intensity Box Plot', fontweight='bold')
        axes[1, 0].set_ylabel('Pixel Value')
        
        # Cumulative distribution
        axes[1, 1].hist(normal_pixels, bins=100, alpha=0.7, cumulative=True, 
                       density=True, label='Normal', color='skyblue')
        axes[1, 1].hist(tb_pixels, bins=100, alpha=0.7, cumulative=True, 
                       density=True, label='Tuberculosis', color='lightcoral')
        axes[1, 1].set_title('Cumulative Pixel Distribution', fontweight='bold')
        axes[1, 1].set_xlabel('Pixel Value')
        axes[1, 1].set_ylabel('Cumulative Probability')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('pixel_intensity_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def correlation_analysis(self, images, labels):
        """Analyze correlations between features"""
        print("\n" + "="*50)
        print("CORRELATION ANALYSIS")
        print("="*50)
        
        # Calculate features for correlation analysis
        features = []
        for i in range(len(images)):
            img = images[i]
            # Extract basic features
            mean_intensity = np.mean(img)
            std_intensity = np.std(img)
            min_intensity = np.min(img)
            max_intensity = np.max(img)
            
            # Per-channel features
            r_mean = np.mean(img[:, :, 0])
            g_mean = np.mean(img[:, :, 1])
            b_mean = np.mean(img[:, :, 2])
            
            features.append([mean_intensity, std_intensity, min_intensity, max_intensity,
                           r_mean, g_mean, b_mean])
        
        features = np.array(features)
        feature_names = ['Mean', 'Std', 'Min', 'Max', 'R_Mean', 'G_Mean', 'B_Mean']
        
        # Create correlation matrix
        correlation_matrix = np.corrcoef(features.T)
        
        # Plot correlation heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   xticklabels=feature_names, yticklabels=feature_names)
        plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('correlation_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print correlation with labels
        print("Correlation with labels:")
        for i, name in enumerate(feature_names):
            corr = np.corrcoef(features[:, i], labels)[0, 1]
            print(f"{name}: {corr:.4f}")

def main():
    """Run complete EDA analysis"""
    analyzer = EDAAnalyzer()
    analyzer.analyze_dataset()

if __name__ == "__main__":
    main()
