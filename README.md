Developing a Transparent Diagnosis Model for Diabetic Retinopathy Using Explainable AI (XAI)
📌 Project Overview
Diabetic Retinopathy (DR) is a leading cause of vision loss. While Deep Learning models offer high accuracy in detecting DR, they often operate as "black boxes," making it difficult for clinicians to trust their decisions.
This project implements a Transparent AI system that not only classifies the severity of Diabetic Retinopathy from fundus images but also provides visual explanations using Explainable AI (XAI) techniques. By highlighting the specific lesions (like microaneurysms or hemorrhages) that influenced the diagnosis, we bridge the gap between AI performance and clinical trust.
✨ Key Features
 * Automated DR Grading: Classifies images into five stages: No DR, Mild, Moderate, Severe, and Proliferative DR.
 * Transparency Module: Uses Grad-CAM (Gradient-weighted Class Activation Mapping) to generate heatmaps.
 * Pre-processing Pipeline: Includes CLAHE (Contrast Limited Adaptive Histogram Equalization) and noise reduction for clearer retinal analysis.
 * High Accuracy: Built on state-of-the-art CNN architectures (ResNet-50/EfficientNet).
🛠️ System Requirements
Hardware
 * GPU: NVIDIA GPU with 8GB+ VRAM (e.g., RTX 3060 or higher) for model training.
 * RAM: 16GB Minimum.
 * Storage: 50GB+ for datasets (APTOS / EyePacs).
Software
 * Language: Python 3.8+
 * Frameworks: TensorFlow/Keras or PyTorch
 * Libraries: OpenCV, NumPy, Matplotlib, Scikit-learn
🚀 Getting Started
1. Installation
Clone the repository and install the dependencies:
git clone [https://github.com/your-username/dr-xai-diagnosis.git](https://github.com/your-username/dr-xai-diagnosis.git)
cd dr-xai-diagnosis
pip install -r requirements.txt

2. Dataset Setup
Download the APTOS 2019 Blindness Detection dataset from Kaggle and place it in the data/ folder.
3. Training the Model
To train the CNN model with the XAI integration:
python train.py --epochs 20 --batch_size 32

4. Running Inference with Transparency
To test a single image and generate the heatmap:
python explain.py --image path/to/retina_image.png

📊 Result Interpretation
When the model makes a prediction, it outputs:
 * Diagnosis: The severity grade (e.g., "Moderate DR").
 * Confidence Score: Percentage probability.
 * Heatmap: A visual overlay showing exactly where the model "looked" to find signs of disease.
📜 License
This project is licensed under the MIT License.
🤝 Contribution
Contributions are welcome! Please open an issue to discuss proposed changes.
