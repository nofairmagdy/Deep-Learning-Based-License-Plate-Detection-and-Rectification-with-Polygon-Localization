# 🚗 WPOD-Net License Plate Detection & Rectification

<p align="center">
  <b>Deep Learning–Based License Plate Detection and Rectification with Polygon Localization</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-DeepLearning-red">
  <img src="https://img.shields.io/badge/Task-License%20Plate%20Detection-blue">
  <img src="https://img.shields.io/badge/Model-WPOD--Net-green">
  <img src="https://img.shields.io/badge/Status-Research-brightgreen">
</p>

---

## 📌 Overview

This project implements a **WPOD-Net-based pipeline** for:

- License Plate Detection  
- Polygon Localization (4-point corners)  
- Perspective Rectification (plate unwarping)  

This work was developed as part of a **Master’s thesis**, focusing on:

- The impact of **feature map stride** on detection performance  
- Architectural improvements using **Feature Pyramid Networks (FPN)**  
- Cross-dataset evaluation (CCPD → THI)

---

## 🧠 Key Contributions

- ✅ Demonstrated the **critical impact of stride selection**  
- ✅ Showed that **stride = 8 significantly outperforms stride = 16**  
- ✅ Implemented and evaluated **FPN with stride 8**  
- ✅ Developed a **top-K affine decoding strategy**  
- ✅ Built a full **training → evaluation → inference pipeline**

---

## 🏗️ Architecture & Stride Analysis

| Model Variant         | Stride | Notes |
|----------------------|--------|------|
| Base WPOD-Net        | 16     | Original configuration |
| Base WPOD-Net        | 8      | Improved detection performance |
| FPN WPOD-Net         | 8      | Final selected model (best performance) |

📌 **Key Finding:**
Reducing the stride from 16 to 8 significantly improves localization accuracy, especially for small and distant license plates.

---

## ⚙️ Model Selection

All architectures share the same class name:

```python
WPODNet