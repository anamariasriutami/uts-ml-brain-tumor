# Brain Tumor MRI Classification with GLCM Features and SVM

Computer Vision midterm project (UTS), Informatics Engineering, ITN Malang. Individual project.

This notebook classifies brain MRI images into **4 classes** (glioma, meningioma, no tumor, pituitary) using **texture features** from the Gray-Level Co-occurrence Matrix (GLCM) and a **Support Vector Machine** (SVM) classifier.

![Confusion matrix](confusion_matrix.png)

## Dataset

| Class | Training | Testing |
|---|---|---|
| glioma | 1,400 | 400 |
| meningioma | 1,400 | 400 |
| notumor | 1,400 | 400 |
| pituitary | 1,400 | 400 |
| **Total** | **5,600** | **1,600** |

The images follow the structure of the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) on Kaggle.

## How it works

1. **Preprocessing:** convert each image to grayscale and resize it to 128 × 128 pixels
2. **Feature extraction:** build a GLCM at distance 1 and 4 angles (0°, 45°, 90°, 135°), then calculate 5 texture features averaged over the 4 angles:
   - Contrast
   - Dissimilarity
   - Homogeneity
   - Energy
   - Correlation
3. **Training:** train an SVM (RBF kernel) on the **Training** folder only, with `StandardScaler` inside a scikit-learn pipeline so the test data never affects normalization
4. **Tuning:** search `C` and `gamma` with 5-fold cross-validation on the training data
5. **Evaluation:** test the best model on the separate **Testing** folder, which the model has never seen

## Results

| Model | Accuracy on Testing set |
|---|---|
| Baseline SVM (C = 1, gamma = scale) | 68.12% |
| Tuned SVM (C = 100, gamma = 1) | **80.50%** |

Best 5-fold cross-validation accuracy on the training data: 83.45%

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| glioma | 0.80 | 0.58 | 0.67 |
| meningioma | 0.71 | 0.76 | 0.73 |
| notumor | 0.87 | 0.96 | 0.91 |
| pituitary | 0.84 | 0.92 | 0.88 |

**Observations**

- **No tumor** and **pituitary** are recognized well (recall 0.96 and 0.92).
- **Glioma** is the hardest class: only 58% of glioma images are detected correctly, and many are confused with meningioma (102 of 400). Texture alone does not capture enough difference between these two tumor types.

## Tech stack

Python, OpenCV, scikit-image, scikit-learn, pandas, NumPy, Matplotlib, seaborn

## How to run

**Google Colab**

1. Upload the `Training` and `Testing` folders to Google Drive
2. Open the notebook in Colab and change `BASE_PATH` in the first cell to your folder location
3. Run all cells

**Local**

```bash
pip install -r requirements.txt
jupyter notebook 2318006AnaKlasifikasiCitraBrainTumorMetodeSVM.ipynb
```

Keep the `Training` and `Testing` folders in the same folder as the notebook.

## Output files

| File | Content |
|---|---|
| `hasil_ekstraksi.csv` | GLCM features of all 7,200 images, with label and split |
| `model_svm.pkl` | Trained pipeline (scaler + SVM), ready for prediction |
| `confusion_matrix.png` | Confusion matrix of the tuned model on the Testing set |

## Limitations

- Only 5 global texture features are used. Shape features, tumor segmentation, or a CNN would likely improve accuracy, especially for glioma.
- This is an educational project and **must not be used for medical diagnosis**.

## Author

Ana Maria Sri Utami
