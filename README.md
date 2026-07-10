# Diabetes Prediction and Clustering Analysis 🩺
A comprehensive machine learning pipeline that uses clinical parameters and demographic details to predict the presence of diabetes. The project incorporates both **supervised learning** (for binary classification) and **unsupervised learning** (for patient clustering) using Python and Scikit-Learn.
---
## 📂 Project Structure
```text
422_Project/
├── 422_Lab_project.ipynb         # Main Jupyter Notebook containing code, plots, and analysis
└── README.md                     # Project documentation (this file)
```
---
## 📊 Dataset & Features
The project utilizes the **Diabetes Prediction Dataset**, which contains clinical records of patients along with demographic factors.
### Feature Information:
1. **Target Variable**:
   * `diabetes` (Binary: `0` = No Diabetes, `1` = Diabetes)
2. **Numerical Columns**:
   * `age`: Age of the patient.
   * `bmi`: Body Mass Index (BMI).
   * `HbA1c_level`: Average blood sugar level over the past 3 months.
   * `blood_glucose_level`: Current blood glucose concentration.
3. **Categorical / Binary Columns**:
   * `gender`: Mapped to binary values (`Female` ➔ `0`, `Male` ➔ `1`). Records labeled `Other` are removed.
   * `hypertension`: Presence of high blood pressure (`0` or `1`).
   * `heart_disease`: Presence of heart issues (`0` or `1`).
   * `smoking_history`: One-hot encoded categorical history (`No Info`, `never`, `former`, `current`, `not current`, `ever`).
---
## ⚙️ ML Pipeline Steps
### 1. Data Cleaning & Preprocessing
* **Noise Filtering**: Records with missing target labels (`diabetes`) and records with `gender = 'Other'` are dropped.
* **Missing Value Imputation**: 
  * Numerical features are filled with their **median** value.
  * Categorical features are filled with their **mode** value.
* **Feature Encoding**:
  * Binary mapping is applied to `gender`.
  * One-hot encoding (`pd.get_dummies`) is applied to `smoking_history`.
* **Feature Scaling**: Numerical columns (`age`, `bmi`, `HbA1c_level`, `blood_glucose_level`) are standardized using `StandardScaler`.
* **Data Splitting**: Split into training and testing datasets for validation.
### 2. Supervised Classification
Three distinct classification models are implemented and evaluated:
* **K-Nearest Neighbors (KNN)** (Hyperparameter: $K=5$)
* **Logistic Regression** (Regularized optimization)
* **Neural Network (MLP Classifier)** (Architecture: two hidden layers of size `64` and `32`, using `ReLU` activation)
### 3. Unsupervised Clustering
* **K-Means Clustering** ($K=2$) is applied to patient features to identify natural groupings and evaluate if the clusters correlate with the true target labels (`diabetes` vs. `no diabetes`).
---
## 📈 Model Performance Results
The models were tested on a validation dataset of **17,982 records**. The Neural Network (MLP) achieved the highest overall metrics.
### Performance Summary:
|
 Machine Learning Model 
|
 Accuracy 
|
 ROC-AUC Score 
|
 Precision (Class 1) 
|
 Recall (Class 1) 
|
 F1-Score (Class 1) 
|
|
:---
|
:---:
|
:---:
|
:---:
|
:---:
|
:---:
|
|
**
Neural Network (MLP)
**
|
**
96.62%
**
|
**
0.9644
**
|
**
0.94
**
|
**
0.64
**
|
**
0.76
**
|
|
**
K-Nearest Neighbors (KNN)
**
|
 95.67% 
|
 0.8945 
|
 0.86 
|
 0.58 
|
 0.70 
|
|
**
Logistic Regression
**
|
 95.47% 
|
 0.9469 
|
 0.84 
|
 0.58 
|
 0.68 
|
---
### Confusion Matrices:
#### 🧠 Neural Network (MLP)
```text
[[16398    57]   # True Negative (No Diabetes), False Positive
 [  550   977]]   # False Negative, True Positive (Diabetes)
```
#### 👥 K-Nearest Neighbors (KNN)
```text
[[16311   144]
 [  635   892]]
```
#### 📈 Logistic Regression
```text
[[16287   168]
 [  646   881]]
```
---
## 🛠️ Prerequisites & Setup
To run the notebook, make sure you have python and the following scientific packages installed:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn notebook
```
### Running the Notebook:
1. Open a terminal in this directory.
2. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
3. Open [422_Lab_project.ipynb](file:///C:/Users/User/.gemini/antigravity/scratch/422_Project/422_Lab_project.ipynb).
4. **Note on Dataset Path**: The notebook loads the dataset from a Google Drive path. When running locally, download the `diabetes_dataset.csv` file, save it to the same directory, and update the dataset loading cell:
   ```python
   # Replace Google Drive path with local path:
   dataset = pd.read_csv("diabetes_dataset.csv")
   ```
