# Brain Tumor Segmentation Project

## Project Overview
This project focuses on automated **brain tumor segmentation** from Magnetic Resonance (MR) images using deep learning techniques. The primary goal is to develop and evaluate segmentation models capable of accurately identifying and segmenting brain tumors in medical imaging data, with particular attention to **performance analysis across different demographic groups**.

---

## Project Objectives
- **Automated Tumor Segmentation:** Develop deep learning models capable of accurately segmenting brain tumors from MR images.  
- **Model Comparison:** Evaluate and compare different segmentation architectures (**U-Net** and **SegNet**).  
- **Fairness Analysis:** Analyze model performance across different demographic groups, specifically examining **gender-based performance disparities** with proper statistical testing.  
- **Performance Evaluation:** Measure segmentation accuracy using industry-standard metrics (**Dice Coefficient** and **Intersection over Union**).

---

## Dataset
The project utilizes the **LGG (Lower-Grade Glioma) Segmentation Dataset** from Kaggle, which contains:

- 110 patient cases from **The Cancer Genome Atlas (TCGA)** lower-grade glioma collection  
- Brain MR images in `.tif` format  
- Binary segmentation masks corresponding to **FLAIR abnormality regions (tumor regions)**  
- Patient metadata including gender, age, tumor location, and more.

### Data Download and Placement
1. **Download:** [LGG MRI Segmentation Dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)  
2. **Unzip:** You should have a folder named `lgg-mri-segmentation`.  
3. **Place:** Rename this folder to `kaggle_3m` and place it inside your project directory.  
   - The `prepare_dataset.py` script expects the dataset path as `kaggle_3m/data.csv`.

---

## Project Structure
```plaintext
Brain_tumor/
├── kaggle_3m/                    # Dataset directory (downloaded from Kaggle)
│   ├── data.csv                  # Patient metadata
│   └── [Patient folders]/        # MR images and masks
├── prepare_dataset.py            # Data preprocessing and splitting
├── train_and_evaluate.py         # Model training and evaluation
├── evaluate_fairness.py          # Comprehensive gender-based analysis
├── requirements.txt              # Project dependencies
├── train_paths.csv               # Training data paths (generated)
├── validation_paths.csv          # Validation data paths (generated)
├── test_paths.csv                # Test data paths (generated)
└── README.md                     # This file
```

---

## How to Run

### Step 1: Set Up Your Environment
```bash
# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Prepare the Dataset
```bash
python prepare_dataset.py
```
**Output:** Generates `train_paths.csv`, `validation_paths.csv`, and `test_paths.csv`.

### Step 3: Train and Evaluate the Models
```bash
python train_and_evaluate.py
```
**Output:** Creates `unet_model.keras` and `segnet_model.keras`, and prints Dice and IoU scores.

### Step 4: Evaluate Gender Fairness
```bash
python evaluate_fairness.py
```
**Output:** Generates a detailed statistical report and saves results to `gender_analysis_results.csv`.

---

## Methodology

### 1. Data Preprocessing (`prepare_dataset.py`)
- **Gender-based stratified splitting** (1 = Male, 2 = Female)
- **Patient-level split** to prevent data leakage  
- **Balanced tumor/non-tumor samples**
- **Metadata extraction** (Patient ID, Age)

### 2. Model Architectures (`train_and_evaluate.py`)
#### U-Net
- Encoder-Decoder with skip connections  
- Output: Binary segmentation (Sigmoid)

#### SegNet
- Encoder-Decoder without skip connections  
- Output: Binary segmentation (Sigmoid)

**Training Configuration:**
- Optimizer: Adam  
- Loss: 0.7 * Dice Loss + 0.3 * Binary Cross-Entropy  
- Metrics: Accuracy, Dice, IoU  
- Batch Size: 16  
- Image Size: 256×256  
- Callbacks: EarlyStopping, ModelCheckpoint

### 3. Evaluation Metrics
| Metric | Formula | Range | Interpretation |
|---------|----------|--------|----------------|
| **Dice Coefficient (F1)** | 2·|A∩B| / (|A|+|B|) | [0,1] | 1 = perfect overlap |
| **IoU** | |A∩B| / |A∪B| | [0,1] | 1 = perfect segmentation |

### 4. Gender-Based Fairness Analysis (`evaluate_fairness.py`)
- **Patient-level aggregation** (avoids pseudoreplication)  
- **Statistical testing:** Shapiro-Wilk → Welch’s t-test or Mann-Whitney U  
- **Effect Size:** Cohen’s d  
- **Confidence Intervals:** Bootstrap (95%)  
- **Confounder check:** Age differences

---

## Technical Stack
- **Python 3.x**
- **TensorFlow / Keras**
- **NumPy, Pandas, PIL (Pillow)**
- **scikit-learn**
- **scipy**

---

## Key Features & Fixes

### ✅ `prepare_dataset.py`
- Patient-level data splitting (no leakage)
- Robust path and error handling
- Logging support

### ✅ `train_and_evaluate.py`
- Combined loss (Dice + BCE)
- Safe batch processing and data augmentation
- Per-image metric computation

### ✅ `evaluate_fairness.py`
- Proper statistical test selection
- Effect size and confidence intervals
- Automatic confounder detection

---

## Statistical Analysis Summary
- **Normality Test:** Shapiro-Wilk  
- **Parametric Test:** Welch’s t-test (normal)  
- **Non-parametric Test:** Mann-Whitney U (non-normal)  
- **Effect Size:** Cohen’s d  
- **Confidence Intervals:** Bootstrap (95%)  

**Interpretation Guidelines:**
- p < 0.05 → Significant difference  
- d < 0.2: Negligible | 0.2–0.5: Small | 0.5–0.8: Medium | >0.8: Large

**Sample Size:**  
- Current: 5 patients per gender (preliminary)  
- Recommended: ≥20–30 patients per group

---

## Applications
- **Medical Diagnosis:** Aid radiologists in tumor detection.  
- **Treatment Planning:** Support for surgical strategies.  
- **Research:** Explore tumor patterns and bias in AI.  
- **Fairness Assessment:** Promote equitable healthcare AI.

---

## Future Enhancements
- Inclusion of age and race in fairness analysis  
- Regression-based confounder control  
- Advanced architectures (Attention U-Net, DeepLab)  
- Multi-class & 3D segmentation  

---

## Ethical Considerations
This project emphasizes **fairness and equity** in medical AI by ensuring balanced performance across demographics, supporting responsible and transparent deployment in healthcare.

---

## Dataset Attribution
- **Source:** The Cancer Imaging Archive (TCIA)  
- **Dataset:** LGG Segmentation Dataset (Kaggle)  
- **Reference:** TCGA Lower-Grade Glioma collection  
- **License:** Refer to dataset’s original terms of use.

---

## Troubleshooting
| Issue | Solution |
|--------|-----------|
| CSV files missing | Run `prepare_dataset.py` |
| Model files missing | Run `train_and_evaluate.py` |
| Memory errors | Reduce `batch_size` |
| Small sample warning | Expected in fairness analysis |
| Dataset not found | Ensure folder renamed to `kaggle_3m` |

---

## License
Please refer to the dataset’s original license and usage terms.
