"""
Baseline SVM classifier implementation
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def load_model():
    """Load and return the baseline SVM model"""
    # SVM with RBF kernel and probability estimates
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(
            kernel='rbf',
            probability=True,
            random_state=42
        ))
    ])
    return model


def predict(model, X):
    """Make predictions using the model"""
    return model.predict(X)


def predict_proba(model, X):
    """Make probability predictions using the model"""
    return model.predict_proba(X)


def get_model_info():
    """Return information about this model"""
    return {
        'name': 'Baseline SVM',
        'version': '1.0',
        'description': 'Support Vector Machine with RBF kernel',
        'author': 'Baseline Team',
        'requires_preprocessing': False,
        'supports_probability': True,
        'model_type': 'kernel',
        'task_type': 'classification'
    }