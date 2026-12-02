#!/usr/bin/env python
# coding: utf-8

# # HealthTrack AI – Condition Prediction Project
# HealthTrack AI is a machine learning-based healthcare assistance application designed to identify potential health conditions based on user-reported symptoms. The application uses a trained Logistic Regression model to analyze the entered symptoms and predict the most likely health conditions along with their confidence scores.

# ## Step 1 : Analysis of dataset

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

Dataset = pd.read_csv("/content/dataset.csv")
print("Shape:", Dataset.shape)
Dataset.head()


# Symptom Severity Dataset

# In[3]:


Symptom_severity = pd.read_csv("/content/Symptom-severity.csv")
print("Shape:", Symptom_severity.shape)
Symptom_severity.head()


# Symptom Description Dataset

# In[4]:


Symptom_Description = pd.read_csv("/content/symptom_Description.csv")
print("Shape:", Symptom_Description.shape)
Symptom_Description.head()


# Symptom Precaution Dataset

# In[5]:


Symptom_precaution = pd.read_csv("/content/symptom_precaution.csv")
print("Shape:", Symptom_precaution.shape)
Symptom_precaution.head()


# In[6]:


# Check information of dataset
def find(Dataset, name):
    print(f"\n{name} Information:")
    print(f"Shape: {Dataset.shape}")
    print("\nData Types:")
    print(Dataset.dtypes)
    print("\nMissing Values:")
    print(Dataset.isnull().sum())
    print("\nDescriptive Statistics:")
    display(Dataset.describe(include='all'))

find(Dataset, "Main Dataset")


# In[7]:


def find(Symptom_Description, name):
    print(f"\n{name} Information:")
    print(f"Shape: {Symptom_Description.shape}")
    print("\nData Types:")
    print(Symptom_Description.dtypes)
    print("\nMissing Values:")
    print(Symptom_Description.isnull().sum())
    print("\nDescriptive Statistics:")
    display(Symptom_Description.describe(include='all'))

find(Symptom_Description, "Symptom_Description Dataset")


# In[8]:


def find(Symptom_precaution, name):
    print(f"\n{name} Information:")
    print(f"Shape: {Symptom_precaution.shape}")
    print("\nData Types:")
    print(Symptom_precaution.dtypes)
    print("\nMissing Values:")
    print(Symptom_precaution.isnull().sum())
    print("\nDescriptive Statistics:")
    display(Symptom_precaution.describe(include='all'))

find(Symptom_precaution, "Symptom Precaution Dataset")


# In[9]:


def find(Symptom_severity, name):
    print(f"\n{name} Information:")
    print(f"Shape: {Symptom_severity.shape}")
    print("\nData Types:")
    print(Symptom_severity.dtypes)
    print("\nMissing Values:")
    print(Symptom_severity.isnull().sum())
    print("\nDescriptive Statistics:")
    display(Symptom_severity.describe(include='all'))

find(Symptom_severity, "Symptom Severity Dataset")


# ## Step 3 : Check disease distribution

# In[10]:


import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(14, 8))

disease_counts = Dataset["Disease"].value_counts()

sns.barplot(
    x=disease_counts.values,
    y=disease_counts.index
)

plt.title("Disease Distribution")
plt.xlabel("Number of Samples")
plt.ylabel("Disease")

plt.tight_layout()
plt.show()


# In[11]:


print("Number of diseases:", Dataset["Disease"].nunique())


# ## Step 4 : Analyze symptoms

# In[12]:


symptom_columns = [
    col for col in Dataset.columns
    if col.startswith("Symptom_")
]

print(symptom_columns)


# In[13]:


all_symptoms = set()

for col in symptom_columns:
    all_symptoms.update(
        Dataset[col].dropna().unique()
    )

all_symptoms = sorted(all_symptoms)

print("Total unique symptoms:", len(all_symptoms))


# In[14]:


# Find the most common symptoms
symptom_counts = (
    Dataset[symptom_columns]
    .stack()
    .value_counts())

print(symptom_counts.head(20))


# In[15]:


# Plot the top 10

plt.figure(figsize=(10, 8))

symptom_counts.head(10).sort_values().plot(
    kind="barh"
)

plt.title("Top 10 Most Common Symptoms")
plt.xlabel("Frequency")
plt.ylabel("Symptom")

plt.tight_layout()
plt.show()


# In[16]:


# Analyze number of symptoms per record

Dataset["Number_of_Symptoms"] = Dataset[
    symptom_columns
].notna().sum(axis=1)

print(
    Dataset["Number_of_Symptoms"].describe()
)


# In[17]:


# Visualize
plt.figure(figsize=(8, 5))

sns.histplot(
    Dataset["Number_of_Symptoms"],
    bins=17
)

plt.title("Number of Symptoms per Record")
plt.xlabel("Number of Symptoms")
plt.ylabel("Number of Records")

plt.show()


# ## Step 5 : Clean Disease names and Symptom names

# In[18]:


# clean symptom names

def clean_symptom(x):
    if pd.isna(x):
        return x

    x = str(x).strip().lower()
    x = x.replace("-", "_")
    x = x.replace(" ", "_")

    while "__" in x:
        x = x.replace("__", "_")

    return x


for col in symptom_columns:
    Dataset[col] = Dataset[col].apply(clean_symptom)


# In[19]:


Dataset["Disease"] = (
    Dataset["Disease"]
    .astype(str)
    .str.strip()
)


# In[20]:


# Remove the extra column
Dataset = Dataset.drop(
    columns=["Number_of_Symptoms"]
)


# ##  Step 6 : Let's Prepare X and Y
# 
# Convert symptoms into 0/1 features for X Dataset

# In[21]:


from sklearn.preprocessing import MultiLabelBinarizer

symptom_lists = Dataset[symptom_columns].apply(
    lambda row: row.dropna().tolist(),
    axis=1
)

mlb = MultiLabelBinarizer()

X = mlb.fit_transform(symptom_lists)

X = pd.DataFrame(
    X,
    columns=mlb.classes_
)

y = Dataset["Disease"]


# In[22]:


print("X shape:", X.shape)
print("y shape:", y.shape)

display(X.head())


# In[23]:


print("X shape:", X.shape)
print("Number of diseases:", y.nunique())
print("Number of symptoms:", X.shape[1])


# In[24]:


print("\nAny missing values in X")
print(X.isnull().sum().sum())

print("\nAny missing values in y")
print(y.isnull().sum())

print("\nDisease distribution:")
print(y.value_counts())


# In[25]:


# find which symptoms occur most frequently.

symptom_frequency = X.sum().sort_values(ascending=False)
print(symptom_frequency.head(20))

plt.figure(figsize=(10, 8))

symptom_frequency.head(20).sort_values().plot(
    kind="barh"
)
plt.title("Top 20 Most Frequent Symptoms")
plt.xlabel("Number of Records")
plt.ylabel("Symptom")
plt.tight_layout()
plt.show()


# ## Step 7 : Train Random Forest

# In[26]:


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

rf_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)


# In[27]:


feature_importance = pd.Series(
    rf_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print(feature_importance.head(20))


# In[28]:


plt.figure(figsize=(10, 8))

feature_importance.head(20).sort_values().plot(
    kind="barh"
)

plt.title("Top 20 Important Symptoms for Disease Prediction")
plt.xlabel("Feature Importance")
plt.ylabel("Symptom")

plt.tight_layout()
plt.show()


# In[29]:


# Evaluate the model
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

y_pred = rf_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# During the initial evaluation, Random Forest achieved 100% accuracy. However, need to verify whether this result was reliable, so I performed duplicate data analysis.

# ## Step 8 : Performed duplicate data analysis

# In[31]:


# Check for duplicate symptom combinations
duplicate_count = Dataset.duplicated(
    subset=symptom_columns + ["Disease"]
).sum()

print("Duplicate rows:", duplicate_count)
print("Percentage duplicated:",
      round(duplicate_count / len(Dataset) * 100, 2), "%")


# In[32]:


# Count duplicate rows
print("Total rows:", Dataset.shape[0])
print("Duplicate rows:", Dataset.duplicated().sum())

# Remove exact duplicates
df_cleaned = Dataset.drop_duplicates()

print("Rows after removing duplicates:", df_cleaned.shape[0])
print("Remaining duplicates:", df_cleaned.duplicated().sum())


# Dataset has a serious duplication issue.<br>
# Dataset quality report state that **4,616 rows (93.82% of the dataset)** were duplicates. This indicated that the dataset contained a large amount of repeated information, which could lead to misleadingly high accuracy due to data leakage.<br>
# Dataset quality report<br>
# **4,920**
# Total records<br>
# **4,616**
# Duplicate records<br>
# **93.82%**
# Duplicate percentage<br>
# **304**
# Unique records remaining<br>
# 
# 
# Unique data proportion
# **6.18%**

# In[33]:


# Check disease distribution
print(df_cleaned['Disease'].value_counts())


# In[34]:


# Check the number of unique diseases

print("Unique diseases:", df_cleaned['Disease'].nunique())


# In[35]:


# Check symptom columns
print(df_cleaned.shape)
print(df_cleaned.head())
print(df_cleaned.isnull().sum())


# In[36]:


# Check disease distribution after deduplication
print(df_cleaned['Disease'].value_counts())


# In[38]:


print("Original distribution:")
print(Dataset['Disease'].value_counts())

print("\nCleaned distribution:")
print(df_cleaned['Disease'].value_counts())


# After identifying the duplicates, I decided to remove them and reconsider my model selection.<br>
# 
# I chose **Logistic Regression** for my final implementation because it is a simpler classification algorithm, computationally efficient, and suitable for a smaller, structured dataset.<br>
# 
# My main objective was not just to achieve 100% accuracy, but to build a model with more reliable evaluation results and a clear prediction process.

# ## Step 9 : train LogisticRegression models
# 

# In[42]:


X = df_cleaned.drop('Disease', axis=1)
y = df_cleaned['Disease']


# In[43]:


import pandas as pd

X_encoded = pd.get_dummies(
    X.stack().str.strip()
).groupby(level=0).max()

X_encoded = X_encoded.reindex(X.index, fill_value=0)

print("Encoded shape:", X_encoded.shape)
display(X_encoded.head())


# In[46]:


X_encoded = X_encoded.astype(int)

print(X_encoded.dtypes.unique())
print(X_encoded.shape)


# In[49]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# In[50]:


from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression(
    max_iter=2000,
    random_state=42,
    class_weight='balanced'
)

lr_model.fit(X_train, y_train)

print("Logistic Regression training completed!")


# In[51]:


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

y_pred_lr = lr_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Precision:", precision_score(y_test, y_pred_lr, average='weighted'))
print("Recall:", recall_score(y_test, y_pred_lr, average='weighted'))
print("F1 Score:", f1_score(y_test, y_pred_lr, average='weighted'))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr, zero_division=0))


# In[53]:


import pandas as pd

# Create an empty input with all 131 symptom features
patient_input = pd.DataFrame(
    0,
    index=[0],
    columns=X_train.columns
)

# Patient symptoms
symptoms = [

    'high_fever',
    'vomiting'
]

# Set selected symptoms to 1
for symptom in symptoms:
    if symptom in patient_input.columns:
        patient_input.loc[0, symptom] = 1
    else:
        print(f"Unknown symptom: {symptom}")

# Predict disease
prediction = lr_model.predict(patient_input)

print("Patient symptoms:", symptoms)
print("Predicted disease:", prediction[0])


# ## Step 10 : Save model

# In[54]:


# Save model
import joblib

model_bundle = {
    "model": lr_model,
    "feature_names": list(X_train.columns)
}

joblib.dump(model_bundle, "model_bundle.joblib")


# In[56]:


import joblib
import pandas as pd
import numpy as np
import gradio as gr
import tempfile
import os
import html

# Load trained model
bundle = joblib.load("model_bundle.joblib")

model = bundle["model"]
feature_names = bundle["feature_names"]

print("Model loaded successfully!")
print("Number of symptom features:", len(feature_names))
print("Available symptoms:", feature_names)


# In[58]:


print("Severity columns:")
print(Symptom_severity.columns.tolist())

print("Description columns:")
print(Symptom_Description.columns.tolist())

print("Precaution columns:")
print(Symptom_precaution.columns.tolist())


# In[59]:


# Predict disease
predicted_disease = lr_model.predict(patient_input)[0]

# Extract description using predicted disease
description = Symptom_Description.loc[
    Symptom_Description["Disease"] == predicted_disease,
    "Description"
].iloc[0]

# Extract precautions using predicted disease
precautions = Symptom_precaution.loc[
    Symptom_precaution["Disease"] == predicted_disease
].iloc[0, 1:].tolist()

# Calculate symptom severity using symptom weights
severity_data = Symptom_severity[
    Symptom_severity["Symptom"].isin(symptoms)
]

total_severity = severity_data["weight"].sum()

print("Predicted Disease:", predicted_disease)
print("Description:", description)
print("Precautions:", precautions)
print("Total Symptom Severity:", total_severity)


# ## Step 11 : Create an interactive HTML + CSS + Python application using Gradio.

# Step 1. Install Gradio

# In[63]:


get_ipython().system('pip install -q gradio')


# Step 2. Create the prediction function

# In[64]:


import gradio as gr
import pandas as pd
import numpy as np
import tempfile
import html

def predict_health(user_symptoms):

    # 1. Validate input
    if not user_symptoms or not user_symptoms.strip():
        return "Please enter at least one symptom", None

    try:
        # 2. Process user symptoms
        symptoms = [
            s.strip().lower().replace(" ", "_")
            for s in user_symptoms.split(",")
            if s.strip()
        ]

        # 3. Create input with all model features
        patient_input = pd.DataFrame(
            0,
            index=[0],
            columns=feature_names
        )

        matched_symptoms = []

        for symptom in symptoms:
            if symptom in patient_input.columns:
                patient_input.loc[0, symptom] = 1
                matched_symptoms.append(symptom)

        if not matched_symptoms:
            return (
                "Unable to predict conditions at this time. "
                "Please enter valid supported symptoms.",
                None
            )

        # 4. Predict top 3 diseases
        probabilities = lr_model.predict_proba(patient_input)[0]
        classes = lr_model.classes_

        if len(classes) < 3:
            return "Unable to predict conditions at this time", None

        top_indices = np.argsort(probabilities)[::-1][:3]

        # 5. Calculate symptom severity score
        severity_data = Symptom_severity[
            Symptom_severity["Symptom"].isin(matched_symptoms)
        ]

        total_severity = pd.to_numeric(
            severity_data["weight"], errors="coerce"
        ).fillna(0).sum()

        # 6. Start building results
        result_html = """
        <div class="result-heading">
            <h2>🩺 Your Health Assessment Results</h2>
            <p>Potential conditions identified by HealthTrack AI</p>
        </div>
        """

        report = []
        report.append("HEALTHTRACK AI - HEALTH ASSESSMENT")
        report.append("=" * 45)
        report.append("Entered symptoms: " + ", ".join(matched_symptoms))
        report.append(f"Symptom severity weight score: {total_severity}")
        report.append("")

        # 7. Extract description and precautions
        for rank, idx in enumerate(top_indices, start=1):

            disease = str(classes[idx])
            confidence = float(probabilities[idx]) * 100

            # Get disease description
            disease_description = Symptom_Description.loc[
                Symptom_Description["Disease"].astype(str).str.strip().str.lower()
                == disease.strip().lower(),
                "Description"
            ]

            description = (
                disease_description.iloc[0]
                if not disease_description.empty
                else "Description not available."
            )

            # Get precautions
            precaution_row = Symptom_precaution.loc[
                Symptom_precaution["Disease"].astype(str).str.strip().str.lower()
                == disease.strip().lower()
            ]

            if not precaution_row.empty:
                precautions = precaution_row.iloc[0, 1:].dropna().tolist()
            else:
                precautions = []

            # HTML display
            result_html += f"""
            <div class="result-card">

                <div class="condition-title">
                    <span class="rank">#{rank}</span>
                    <h3>{html.escape(disease)}</h3>
                </div>

                <p><b>Model confidence:</b> {confidence:.2f}%</p>

                <div class="progress">
                    <div class="progress-fill"
                         style="width:{confidence}%"></div>
                </div>

                <p><b>Description</b></p>
                <p>{html.escape(str(description))}</p>

                <p><b>Precautions</b></p>
                <ul>
                    {"".join(
                        f"<li>{html.escape(str(p))}</li>"
                        for p in precautions
                    ) if precautions else "<li>No precautions available in dataset.</li>"}
                </ul>

            </div>
            """

            # Add to downloadable report
            report.append(f"Prediction #{rank}: {disease}")
            report.append(f"Confidence: {confidence:.2f}%")
            report.append(f"Description: {description}")
            report.append("Precautions:")

            for precaution in precautions:
                report.append(f"- {precaution}")

            report.append("")

        # 8. Severity information
        result_html += f"""
        <div class="severity-card">
            <h3>Symptom Severity Weight Score</h3>
            <h2>{total_severity}</h2>
            <p>Sum of the weights of your entered symptoms.
            This is an experimental score, not a clinical severity classification.</p>
        </div>
        """

        report.append(f"Symptom severity weight score: {total_severity}")

        # 9. Doctor reminder
        result_html += """
        <div class="doctor-card">
            <h3>💚 A Gentle Reminder</h3>
            <p>Your health is important. These results are generated
            by an AI model and are not a medical diagnosis.</p>
            <p>Please consult a qualified healthcare professional
            for proper evaluation and medical advice.</p>
            <p>If you experience severe or urgent symptoms,
            seek medical attention immediately.</p>
        </div>
        """

        report.append("")
        report.append("IMPORTANT: AI predictions are not a medical diagnosis.")
        report.append("Please consult a qualified healthcare professional.")

        # 10. Create downloadable report
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            delete=False,
            encoding="utf-8"
        ) as f:

            f.write("\n".join(report))
            report_path = f.name

        return result_html, report_path

    except Exception as e:
        print("Prediction error:", str(e))

        return (
            "Unable to predict conditions at this time",
            None
        )


# Step 3. Design the UI using HTML and CSS

# In[65]:


custom_css = """
.gradio-container {
    background: #f3f8fa !important;
    font-family: Arial, sans-serif;
}

#header {
    background: linear-gradient(120deg, #087f8c, #42b7a5);
    color: white;
    text-align: center;
    padding: 30px;
    border-radius: 15px;
}

#header h1 {
    font-size: 34px;
    margin-bottom: 8px;
}

#input-box {
    background: white;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #e0eeee;
}

#predict-btn {
    background: #087f8c;
    color: white;
    border-radius: 10px;
    font-weight: bold;
}

.result-heading {
    text-align: center;
    color: #087f8c;
    margin: 25px 0;
}

.result-card {
    background: white;
    border-left: 5px solid #18a999;
    padding: 20px;
    margin: 15px 0;
    border-radius: 12px;
    box-shadow: 0 3px 10px rgba(0,0,0,0.05);
}

.condition-title {
    display: flex;
    align-items: center;
    gap: 12px;
}

.condition-title h3 {
    color: #087f8c;
}

.rank {
    background: #d9f3ed;
    color: #087f8c;
    padding: 8px 12px;
    border-radius: 50%;
    font-weight: bold;
}

.progress {
    height: 12px;
    background: #e5eeee;
    border-radius: 10px;
    overflow: hidden;
}

.progress-fill {
    height: 12px;
    background: #18a999;
}

.severity-card {
    background: #eaf3fa;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    margin: 20px 0;
}

.doctor-card {
    background: #e6f5f2;
    color: #245c55;
    padding: 20px;
    border-radius: 12px;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: #777;
    padding: 20px;
}
"""


# Step 4. Create and launch the application

# In[66]:


with gr.Blocks(
    theme=gr.themes.Soft(),
    css=custom_css,
    title="HealthTrack AI"
) as app:

    gr.HTML("""
    <div id="header">
        <h1>🩺 HealthTrack AI</h1>
        <p>Your AI-powered preliminary health assessment assistant</p>
        <p>Understand your symptoms with machine learning</p>
    </div>
    """)

    gr.Markdown("## Welcome!")
    gr.Markdown(
        "Enter your symptoms below to explore potential health conditions."
    )

    with gr.Column(elem_id="input-box"):

        symptom_input = gr.Textbox(
            label="Enter Your Symptoms",
            placeholder="Example: high_fever, vomiting, headache",
            lines=4
        )

        gr.Markdown(
            "**Instructions:** Enter multiple symptoms separated by commas."
        )

        predict_button = gr.Button(
            "🔍 Predict Health Conditions",
            elem_id="predict-btn"
        )

    gr.Markdown("## Prediction Results")

    result_output = gr.HTML()

    download_output = gr.File(
        label="Download Your Assessment Report"
    )

    predict_button.click(
        fn=predict_health,
        inputs=symptom_input,
        outputs=[result_output, download_output]
    )

    gr.HTML("""
    <div class="footer">
        <p>HealthTrack AI | AI/ML Project</p>
        <p>For educational purposes only. Not a replacement for medical advice.</p>
    </div>
    """)

app.launch(share=True)


# #Conclusion
# 
# I selected Logistic Regression for the HealthTrack AI application after considering dataset quality, duplicate records, model complexity, and the need for reliable predictions.

# In[ ]:





# In[ ]:




