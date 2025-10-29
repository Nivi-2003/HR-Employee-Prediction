import json
import joblib
import pandas as pd
import os

# ========== INFERENCE CODE ==========
# These functions are called by the SageMaker endpoint [cite: 461]

def model_fn(model_dir):
    """Load model when container starts""" [cite: 463]
    print("Loading model...")
    # Load the model and feature names from the S3 bucket
    model = joblib.load(os.path.join(model_dir, 'model.joblib'))
    features = json.load(open(os.path.join(model_dir, 'feature_names.json')))
    print("Model and features loaded.")
    return {'model': model, 'features': features}

def input_fn(request_body, content_type):
    """Parse incoming request""" [cite: 468]
    if content_type == 'application/json':
        data = json.loads(request_body)
        # The Lambda function sends data in 'model_input'
        # We must convert the dictionary of lists to a DataFrame
        # e.g., {'Age': [35], 'Department': ['Sales']}
        return pd.DataFrame(data)
    else:
        raise ValueError(f"Unsupported content type: {content_type}")

def predict_fn(input_data, model_dict):
    """Make prediction""" [cite: 472]
    model = model_dict['model']
    features = model_dict['features']

    # Preprocess same as training [cite: 474]
    # 1. One-hot encode
    processed_data = pd.get_dummies(input_data)

    # 2. Reindex to match training features
    # Add any missing columns from training (with value 0)
    missing_cols = set(features) - set(processed_data.columns)
    for c in missing_cols:
        processed_data[c] = 0

    # Ensure order is identical to training [cite: 475]
    processed_data = processed_data[features]

    # Predict
    pred = model.predict(processed_data) [cite: 477]
    prob = model.predict_proba(processed_data) [cite: 478]

    return {
        'predictions': pred.tolist(),
        'probabilities': prob.tolist()
    }

def output_fn(prediction, accept):
    """Format response""" [cite: 484]
    if accept == 'application/json':
        return json.dumps(prediction), 'application/json'
    else:
        raise ValueError(f"Unsupported accept type: {accept}")

# ========== TRAINING CODE ==========
# We aren't re-training, but SageMaker requires this section.
# We will just copy the model files from S3 to the model directory.

if __name__ == '__main__':
    import shutil

    # S3 path where your files are
    input_dir = '/opt/ml/input/data/train'
    # Path SageMaker expects model artifacts
    model_dir = '/opt/ml/model'

    print("Copying model files...")
    shutil.copy(os.path.join(input_dir, 'model.joblib'), model_dir)
    shutil.copy(os.path.join(input_dir, 'feature_names.json'), model_dir)
    print("Files copied.")