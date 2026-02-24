# Jetson-Textile-Defect-Detection
Real-time textile defect detection system using YOLOv8 and NVIDIA TensorRT, deployed on Jetson Orin Nano for automated industrial quality control.
# AI Automated Quality Control - Textile Defect Detection
**Certified Jetson AI Specialist Project**

## 1. Description
This project implements a real-time computer vision system to detect defects (holes, stains, etc.) in textile products using a deep learning approach.
This project focuses on automating the quality control process for the textile industry, specifically designed for high-volume environments like Zalando's logistics hubs. 
The core objective is to detect critical fabric defects—such as holes, snags, and stains—in real-time. 
Manual inspection is often slow and prone to human error; this system leverages the NVIDIA Jetson Orin Nano's high-performance AI capabilities to provide a consistent, 
24/7 inspection layer. By combining YOLOv8's speed with TensorRT optimization, the system ensures that only "A-Grade" products proceed through the supply chain, 
significantly reducing return rates and operational costs.

## 2. Hardware used
* NVIDIA Jetson Orin Nano (8GB)
* 256GB NVMe SSD (for high-speed inference)
* USB Webcam (1080p)
* Custom LED Lighting setup

## 3. Tech Stack
* **Dataset Management:** Roboflow
* **Model:** YOLOv8 (Ultralytics)
* **Optimization:** TensorRT
* **Inference Engine:** Python + OpenCV

## 4. Installation & Setup
1. **Flashing the Orin Nano:** Used NVIDIA SDK Manager to install JetPack 6.2.2 on the NVMe SSD.
2. **Environment Setup:**
```bash
pip install ultralytics roboflow opencv-python
