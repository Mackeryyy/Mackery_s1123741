# Industrial Anomaly Detection Using PatchCore

**An Automated Industrial Quality Inspection System**

## 1. Project Overview

This project develops an automated industrial anomaly detection system using **PatchCore** and deep learning techniques. The system identifies defective products and highlights anomalous regions in product images.

The application integrates a ResNet-18 category classifier with PatchCore anomaly detection and provides an interactive inspection interface using Streamlit.

The project uses the **MVTec Anomaly Detection (MVTec AD)** dataset, which contains 15 industrial product categories.

## 2. Project Objectives

- Automatically identify the category of an uploaded product image.
- Detect normal and defective products.
- Localize potential defects using anomaly maps and predicted masks.
- Visualize inspection results through an interactive interface.
- Generate PDF inspection reports for quality inspection records.

## 3. Methodology

The system follows a two-stage inspection process.

### Stage 1: Product Category Classification

A ResNet-18 image classification model predicts the product category from the uploaded image.

### Stage 2: Anomaly Detection Using PatchCore

The predicted category is used to select the corresponding PatchCore model checkpoint. PatchCore then analyzes the image and identifies anomalous regions.

### Inspection Workflow

1. Upload an industrial product image.
2. Predict its product category using ResNet-18.
3. Load the corresponding PatchCore model.
4. Calculate the anomaly score.
5. Generate an anomaly map and heatmap.
6. Produce a predicted defect mask and final visualization.
7. Display the inspection result and generate a PDF report.

## 4. Dataset

The project uses the MVTec AD dataset, containing the following 15 categories:

- Bottle
- Cable
- Capsule
- Carpet
- Grid
- Hazelnut
- Leather
- Metal Nut
- Pill
- Screw
- Tile
- Toothbrush
- Transistor
- Wood
- Zipper

**Note:** The dataset is not included in this repository. Users must obtain the dataset separately and place it in the expected directory.

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| ResNet-18 | Product category classification |
| PatchCore | Industrial anomaly detection |
| Anomalib | Anomaly detection implementation |
| Streamlit | Interactive web application |
| OpenCV | Image processing |
| Matplotlib | Result visualization |

## 6. Project Structure

```text
Mackery_s1123741/
│
├── README.md
├── index.html
├── Industrial_Anomaly_Detection_Final_Presentation.pptx
│
├── Source_Code/
│   ├── README.md
│   ├── app.py
│   ├── train_all_categories.py
│   ├── train_category_classifier_v2.py
│   ├── detailed_evaluation.py
│   ├── evaluate_dataset.py
│   ├── pixel_evaluation.py
│   ├── compare_threshold_masks.py
│   ├── rotation_robustness_test.py
│   ├── smoothing_analysis.py
│   ├── threshold_analysis.py
│   ├── training_size_experiment.py
│   ├── inspect_dataset.py
│   └── requirements.txt
│
├── models/
│   └── category_classifier.pth
│
├── datasets/
│   └── MVTecAD/
│
└── results/
    ├── Patchcore/
    │   └── MVTecAD/
    │
    └── Inspection_Reports/
        └── Inspection_Report_*.pdf
```

*The dataset and trained model checkpoints may need to be obtained or generated separately. The structure above describes the expected local project layout.*

## 7. Installation and Setup

### Requirements

- Python 3.12.7
- pip
- Git
- Required Python packages listed in `Source_Code/requirements.txt`

### Step 1: Clone the repository

```bash
git clone https://github.com/Mackeryyy/Mackery_s1123741.git
cd Mackery_s1123741
```

### Step 2: Create a virtual environment

```bash
python -m venv anomaly_env
```

Activate it on Windows PowerShell:

```powershell
.\anomaly_env\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
pip install -r Source_Code/requirements.txt
```

### Step 4: Prepare the dataset and trained models

Place the MVTec AD dataset in:

```text
datasets/MVTecAD/
```

Place the trained category classifier in:

```text
models/category_classifier.pth
```

Place the PatchCore checkpoints in their corresponding category directories under:

```text
results/Patchcore/MVTecAD/
```

Ensure that the checkpoint folder structure matches the paths expected by the application.

## 8. Running the Application

From the main project directory, activate the virtual environment and execute:

```bash
streamlit run Source_Code/app.py
```

The application will normally open at:

```text
http://localhost:8501
```

Upload an image to begin the automatic inspection process.

## 9. Evaluation Results

The following evaluation results were obtained during project experiments:

| Evaluation Metric | Result |
|---|---:|
| Image AUROC | 1.0000 |
| Image F1 Score | 0.9920 |
| Pixel AUROC | 0.9856 |
| Pixel F1 Score | 0.7274 |
| ResNet-18 Test Accuracy | 100% |

The category classifier achieved 100% accuracy on a held-out test set of 1,728 images.

The results indicate strong image-level anomaly detection performance. Pixel-level F1 is lower, indicating that precise defect localization remains an area for improvement.

*These results are based on the project's evaluation experiments and should not be interpreted as a guarantee of performance in real-world industrial environments.*

## 10. Inspection Reports

The system generates PDF inspection reports containing:

- Image name and inspection date
- Predicted product category
- Detection model and backbone
- Processing device
- Anomaly score and classification
- Original image
- Grayscale anomaly map
- Anomaly heatmap
- Predicted defect mask
- Final detection visualization
- Inspection conclusion

Example inspection reports are available in:

`results/Inspection_Reports/`

## 11. Supporting Materials

- **Source Code:** `Source_Code/`
- **Final Presentation:** `Industrial_Anomaly_Detection_Final_Presentation.pptx`
- **Inspection Reports:** `results/Inspection_Reports/`
- **Project Website:** https://mackeryyy.github.io/Mackery_s1123741/

## 12. Limitations and Future Improvements

- Improve pixel-level defect localization.
- Evaluate performance on additional industrial datasets.
- Improve robustness under different lighting and image conditions.
- Optimize inference speed for real-time industrial inspection.
- Expand the system for practical manufacturing environments.

## 13. Author

**Name:** Mackery  
**Student ID:** 1123741

**Project:** Industrial Anomaly Detection Using PatchCore

---

*This project was developed for academic and educational purposes.*
