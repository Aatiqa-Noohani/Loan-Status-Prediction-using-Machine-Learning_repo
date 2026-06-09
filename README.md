# 🏦 Loan Status Prediction using Machine Learning

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Scikit--Learn-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Library](https://img.shields.io/badge/Library-Pandas-blueviolet?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Model](https://img.shields.io/badge/Model-Support%20Vector%20Classifier%20(SVC)-green)](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)

An end-to-end Machine Learning pipeline developed to predict loan application approval statuses (`Y` / `N`) using structural customer profiles. The system leverages an optimized **Support Vector Machine (SVM)** architecture to handle complex risk boundaries, delivering reliable binary classification performance for lending institutions.

---

## 📌 Project Overview

Manual assessment of bank loan criteria introduces operational delays and increases credit risk exposure. This project automates the evaluation workflow by cleaning historical credit parameters, transforming categorical identities into geometric planes, and deploying a **Linear Support Vector Classifier (SVC)** to make automated and accurate approval choices.

### Key Capabilities
* **Systematic Missing Value Strategies:** Drops unpopulated categorical arrays safely to prevent downstream data imbalance.
* **Discrete Category Vector Space Maps:** Normalizes custom metrics (like altering `3+` dependents strings to absolute numerical structures) and translates feature profiles cleanly.
* **Deterministic Baseline Engine:** Leverages a stratified test framework ensuring consistent class distribution configurations.

---

## 📊 Dataset Profile & Feature Mapping

The foundational dataset contains information on **614 applicants across 13 core metrics**. To train the mathematical models effectively, text categories are converted using distinct binary label values:

| Metric Column Name | Feature Type | Vector & Value Level Transformations |
| :--- | :--- | :--- |
| `Loan_ID` | Drop / Exclude | Unique string string sequence identifiers (dropped prior to training). |
| `Gender` | Categorical | `Female` ➡️ **`0`** &nbsp;|&nbsp; `Male` ➡️ **`1`** |
| `Married` | Categorical | `No` ➡️ **`0`** &nbsp;|&nbsp; `Yes` ➡️ **`1`** |
| `Dependents` | Normalized Numeric | String values cleaned. `3+` mapped ➡️ **`4`**, others ➡️ integers (`0`, `1`, `2`). |
| `Education` | Categorical | `Not Graduate` ➡️ **`0`** &nbsp;|&nbsp; `Graduate` ➡️ **`1`** |
| `Self_Employed` | Categorical | `No` ➡️ **`0`** &nbsp;|&nbsp; `Yes` ➡️ **`1`** |
| `ApplicantIncome` | Continuous Numeric | Primary applicant's monthly income value ($). |
| `CoapplicantIncome`| Continuous Numeric | Secondary co-applicant's monthly income value ($). |
| `LoanAmount` | Continuous Numeric | Requested funding volume threshold (in thousands). |
| `Loan_Amount_Term` | Continuous Numeric | Repayment window constraint profile represented in days. |
| `Credit_History` | Categorical Binary | Credit score criteria met parameters (`0.0` or `1.0`). |
| `Property_Area` | Multi-Class Category| `Rural` ➡️ **`0`** &nbsp;|&nbsp; `Semiurban` ➡️ **`1`** &nbsp;|&nbsp; `Urban` ➡️ **`2`** |
| **`Loan_Status` (Target)** | Binary Output Label | **`N` (Rejected)** ➡️ **`0`** &nbsp;|&nbsp; **`Y` (Approved)** ➡️ **`1`** |

---

## 🛠️ Pipeline Architecture

```mermaid
graph TD
    A[Raw Loan Database Ingestion] --> B[systematic Null Row Pruning .dropna]
    B --> C[Dependents String Regularization 3+ to 4]
    C --> D[Label Encoding Categorical Values to Numeric States]
    D --> E[Isolate Independent Vectors X and Target Labels Y]
    E --> F[Stratified Split: 80% Train / 20% Test]
    F --> G[Instantiate & Fit Linear SVM Engine]
    G --> H[Model Assessment: Training & Test Metrics]
