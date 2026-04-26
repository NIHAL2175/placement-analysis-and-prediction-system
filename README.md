# 🚀 Placement Analysis & Prediction System

<p align="center">
  <img src="https://img.shields.io/badge/Machine%20Learning-RandomForest-blue?style=for-the-badge">
  <img src="https://img.shields.io/badge/Flask-Web%20App-green?style=for-the-badge">
  <img src="https://img.shields.io/badge/Python-3.x-yellow?style=for-the-badge">
  <img src="https://img.shields.io/badge/Database-SQLite-orange?style=for-the-badge">
</p>

---

## 📌 Abstract

This project presents a **complete end-to-end Placement Prediction and Analysis System** that integrates **Machine Learning, Data Analysis, and Web Development**.

The system predicts whether a student will be placed or not and provides:

* Probability-based predictions
* Data-driven analytics
* Skill gap insights
* Ranking and filtering mechanisms

It is designed for **real-world academic use**, combining theoretical ML concepts with practical implementation.

---

## 🎯 Objectives

* Build a predictive model for student placement
* Provide interpretable insights from data
* Identify skill gaps between placed and non-placed students
* Enable interactive data exploration via web interface
* Ensure leakage-free and reliable ML pipeline

---

## 🧠 System Architecture

```text
User Input → Flask App → Preprocessing → ML Model → Prediction
                          ↓
                     Analytics Engine
                          ↓
                 Dashboard / Ranking / Analysis
```

---

## 🔄 Workflow

1. Load dataset
2. Clean and preprocess data
3. Remove leakage columns
4. Train ML model
5. Save model + preprocessing artifacts
6. Use Flask for UI interaction
7. Predict placement & probability
8. Perform analytics and visualization

---

## 🧪 Machine Learning Pipeline

### ✔ Algorithm Used

* Random Forest Classifier
* 300 decision trees

### ✔ Data Processing

* Missing values handled using:

  * Mean (numeric)
  * Mode (categorical)
* Label Encoding applied for categorical features

### ✔ Leakage Prevention

Removed columns like:

* salary
* package
* offer
* placement_result

### ✔ Train/Test Split

* 80% Training
* 20% Testing

### ✔ Output

* Prediction (Placed / Not Placed)
* Probability score

---

## 📊 Features of the System

### 🔹 Prediction Module

* Accepts student inputs
* Uses trained ML model
* Returns prediction + probability

### 🔹 Dashboard

* Placement distribution graph
* CGPA vs placement comparison
* Skill trends
* Correlation heatmap

### 🔹 Ranking System

* Students ranked by probability
* Sorted in descending order
* Efficient pagination

### 🔹 Filtering System

Filter students based on:

* CGPA
* Coding Skills
* Internships
* Projects

### 🔹 Skill Gap Analysis

* Compares placed vs non-placed students
* Calculates feature-wise gaps
* Identifies top improvement areas

---

## 📈 Evaluation Metrics

* Accuracy Score
* Confusion Matrix
* Precision
* Recall
* F1-Score

Ensures model is:
✔ Reliable
✔ Interpretable
✔ Not overfitted

---

## 🗂️ Database Design

### Users Table

* id
* name
* email
* password

### Predictions Table

* student details
* skill scores
* prediction result
* probability

---

## 🌐 Web Application Features

* User authentication (Login/Signup)
* Admin panel for monitoring
* Prediction history storage
* CSV report generation
* Clean UI with navigation

---

## 📂 Project Structure

```bash
placement-prediction-system/
 ┣ app.py
 ┣ train_model.py
 ┣ model/
 ┃ ┗ model.pkl
 ┣ database/
 ┣ templates/
 ┣ static/
 ┣ requirements.txt
 ┗ README.md
```

---

## ⚙️ Installation & Setup

```bash
pip install -r requirements.txt
python train_model.py
python app.py
```

Open browser:
http://127.0.0.1:5000

---

## 🔗 Application Routes

| Route        | Description         |
| ------------ | ------------------- |
| `/dashboard` | Analytics dashboard |
| `/predictor` | Input form          |
| `/predict`   | Prediction result   |
| `/ranking`   | Student ranking     |
| `/filter`    | Filter results      |
| `/analysis`  | Skill gap analysis  |
| `/admin`     | Admin panel         |

---

## 🚀 Performance Optimization

* In-memory caching for dataset
* Pagination for large data
* Optimized preprocessing pipeline
* Efficient feature alignment

---

## ⚠️ Limitations

* Depends on dataset quality
* Limited to structured data
* No real-time industry data

---

## 🔮 Future Enhancements

* Deep Learning models
* Resume-based prediction
* Real-time API integration
* Mobile application
* Cloud deployment

---

## 🎓 Academic Relevance

This project demonstrates:

* Machine Learning pipeline design
* Data preprocessing techniques
* Web application development
* Database integration
* Data visualization

---

## 🧑‍🏫 Viva Questions (Quick Prep)

* What is data leakage?
* Why Random Forest?
* Why probability instead of only prediction?
* How is preprocessing handled?
* What is confusion matrix?

---

