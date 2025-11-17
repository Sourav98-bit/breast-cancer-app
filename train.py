import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib # Used to save the model

print("Starting training script...")

# Load the dataset
try:
    df = pd.read_csv('breast_cancer.csv')
except FileNotFoundError:
    print("Error: breast_cancer.csv not found.")
    print("Please make sure the file is in the same directory as train.py")
    exit()

# --- Feature Selection ---
# Based on your request for "top 5 parameters" and common analysis of this dataset,
# we'll select these 5 key features.
TOP_5_FEATURES = [
    'concave points_worst',
    'perimeter_worst',
    'radius_worst',
    'concave points_mean',
    'area_worst'
]

# --- Data Preprocessing ---
# Convert diagnosis 'M' (Malignant) to 1 and 'B' (Benign) to 0
if 'diagnosis' not in df.columns:
    print("Error: 'diagnosis' column not found in the CSV.")
    exit()
    
df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

# Check if all features are present
for feature in TOP_5_FEATURES:
    if feature not in df.columns:
        print(f"Error: Feature '{feature}' not found in the CSV.")
        exit()

# Check for missing target values
if df['diagnosis'].isnull().any():
    print("Warning: Missing values found in 'diagnosis' column. Dropping rows.")
    df = df.dropna(subset=['diagnosis'])

# Prepare data for modeling
X = df[TOP_5_FEATURES]
y = df['diagnosis']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Model Training ---
# We will create a Scikit-Learn Pipeline.
# This is BEST PRACTICE for deployment because it bundles
# preprocessing (StandardScaler) and the model (LogisticRegression) together.
# This prevents data leakage and ensures new data is scaled correctly.

print("Creating processing and modeling pipeline...")

# Define the steps
# Step 1: Scale the features
scaler = StandardScaler()
# Step 2: Define the model
model = LogisticRegression(random_state=42)

# Create the pipeline
pipeline = Pipeline(steps=[
    ('scaler', scaler),
    ('model', model)
])

# Train the pipeline
print("Training the model...")
pipeline.fit(X_train, y_train)

# --- Evaluate and Save ---
accuracy = pipeline.score(X_test, y_test)
print(f"Model trained with {len(TOP_5_FEATURES)} features.")
print(f"Model Accuracy on Test Set: {accuracy * 100:.2f}%")

# Save the pipeline to a file
model_filename = 'model.pkl'
joblib.dump(pipeline, model_filename)

print(f"Success! Model pipeline saved as '{model_filename}'")
print("You can now run 'python app.py'")