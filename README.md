# 🕺 Metalearning Dance Retargeting

**Advanced GAN-based Human Pose Transfer for Dance Video Generation**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Computer%20Vision-green.svg)](https://mediapipe.dev)


## 🎯 Project Overview

This project implements a sophisticated **Generative Adversarial Network (GAN)** architecture for human pose transfer in dance videos. The system learns to generate realistic human figures performing dance moves by translating skeletal pose representations into photorealistic images.

### 🚀 Key Innovations

1. **Multi-Scale Generator Architecture**: Implementation of both global and local generators for enhanced detail preservation
2. **Residual Block Integration**: Added residual connections to preserve spatial features across different scales
3. **Advanced Loss Functions**: Combination of adversarial, feature matching, and L1 reconstruction losses
4. **Pose Extraction Pipeline**: Automated skeletal pose extraction using MediaPipe for training data generation

## 🏗️ Architecture

### Generator Network
- **Global Generator**: Handles overall structure and composition (512×512 → 256×256 → 512×512)
- **Local Enhancement Network**: Refines high-frequency details and textures
- **Residual Blocks**: 9 residual blocks in global generator, 3 in local enhancer
- **Skip Connections**: Preserve spatial information throughout the network

### Discriminator Network
- **PatchGAN Architecture**: 70×70 receptive field for realistic texture discrimination
- **Multi-scale Evaluation**: Evaluates both real and generated image pairs
- **Conditional Input**: Takes both pose skeleton and target image as input

### Loss Functions
Combined loss function \\
total_loss = adversarial_loss + feature_matching_loss + λ * l1_loss


### Model Architecture Highlights
- **Input Resolution**: 512×512 pixels for high-quality generation
- **Total Parameters**: 26.7M (Generator) + 2.7M (Discriminator)
- **Training Strategy**: Progressive training with multiple loss components
- **Optimization**: Adam optimizer with β₁=0.5, learning rate=2×10⁻⁴

## 📊 Results & Performance

- **Image Resolution**: 512×512 high-definition output
- **Training Dataset**: 27,870 pose-image pairs across 10 video sequences
- **Batch Size**: 8 (optimized for GPU memory constraints)
- **Feature Preservation**: Residual blocks maintain fine-grained spatial details

## 🔧 Technologies Used

- **Deep Learning**: TensorFlow 2.x, Keras
- **Computer Vision**: MediaPipe, OpenCV
- **Data Processing**: NumPy, Matplotlib
- **Architecture**: Generative Adversarial Networks, ResNet-style blocks
- **Hardware**: GPU-accelerated training with CUDA support

