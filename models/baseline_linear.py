"""
Baseline Linear Regression implementation
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def load_model():
    """Load and return the baseline linear regression model"""
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', LinearRegression())
    ])
    return model


def predict(model, X):
    """Make predictions using the model"""
    return model.predict(X)


def get_model_info():
    """Return information about this model"""
    return {
        'name': 'Baseline Linear Regression',
        'version': '1.0',
        'description': 'Standard linear regression with feature scaling',
        'author': 'Baseline Team',
        'requires_preprocessing': False,
        'supports_probability': False,
        'model_type': 'linear',
        'task_type': 'regression'
    }