# HealthTrack_AI_Prediction
HealthTrack AI is a machine learning-based healthcare assistance application designed to identify potential health conditions based on user-reported symptoms. The application uses a trained Logistic Regression model to analyze the entered symptoms and predict the most likely health conditions along with their confidence scores.

![HealthTrack AI UI](Screen.png)

## ✨ Features

1. Symptom input with empty-input validation.
2. Disease prediction using Logistic Regression.
3. Top 3 potential health conditions with confidence scores.
4. Automatic disease description retrieval.
5. Symptom severity weight calculation.
6. Precautionary information from medical datasets.

## 🧠 Machine Learning Model

Algorithm: Logistic Regression<br>
Input Features: 131 symptom features<br>
Task: Multi-class classification<br>

Random Forest was also evaluated during development. Duplicate data analysis revealed 4,616 duplicate rows (93.82%), so data quality was considered when selecting the final model.

## 🛠️ Technologies Used

1. Python
2. Pandas and NumPy
3. Scikit-learn
4. Joblib
5. Gradio
6. HTML and CSS


## 🤖 AI Assistance
ChatGPT was used as an AI assistant during the development of this project, primarily for UI design and generating HTML/CSS suggestions. 


## ⚠️ Disclaimer

HealthTrack AI is an educational machine learning prototype. Its predictions are not medical diagnoses and should not replace professional medical consultation.
