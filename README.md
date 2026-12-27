# Verdant AI — Student well-being prediction using Logistic Regression.

A Machine Learning web application that analyzes students' academic habits, study patterns, AI usage, and other factors to predict outcomes related to student well-being.

Built using the **Logistic Regression** algorithm to classify predictions into High, Medium, and Low categories.

## Application Preview

![Live application interface](assets/application-preview.jpg)

## ✨ Features
- 12 student-related input features.
- Predicts High, Medium, or Low outcomes.
- Interactive and user-friendly interface.
- Displays instant prediction results.

## 🛠️ Technologies Used
- Python
- Logistic Regression
- Scikit-learn
- Flask
- HTML & CSS
- Pickle

## 📊 Input Features
- Major Category
- Year of Study
- Pre-Semester GPA
- Weekly GenAI Hours
- Primary Use Case
- Prompt Engineering Skill
- Paid Subscription
- Traditional Study Hours
- Perceived AI Dependency
- Institutional Policy
- Anxiety Level During Exams
- Skill Retention Score

## 📂 Project Files
- `app.py` – Flask application
- `logistic.pkl` – Trained ML model
- `requirements.txt` – Required libraries

## 🌐 Live Demo
[Try Verdant AI](https://logisticproject-5.onrender.com/)

## Model and evaluation

The application loads a scikit-learn LogisticRegression classifier with 12 numeric features and three output labels: High, Medium and Low. Categorical input encoding is handled by the application.

**Important limitation:** the code falls back to placeholder mappings unless the original training category maps are supplied using `categories.json`. These mappings must match the training encodings for valid predictions. The exact target definition and held-out metrics should also be documented from the training notebook.

This is a learning prototype, not an assessment of a student's mental health.

## 👩‍💻 Author
**Akanksha Aher**

Python | Machine Learning | Data Science

*Note: This project is developed for educational purposes only.*
