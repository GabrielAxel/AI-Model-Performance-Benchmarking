"""
Baseline Gradient Boosting regressor implementation
"""

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def load_model():
    """Load and return the baseline Gradient Boosting model"""
    model = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )
    return model


def predict(model, X):
    """Make predictions using the model"""
    return model.predict(X)


def get_model_info():
    """Return information about this model"""
    return {
        'name': 'Baseline Gradient Boosting',
        'version': '1.0', 
        'description': 'Gradient Boosting regressor with default parameters',
        'author': 'Baseline Team',
        'requires_preprocessing': False,
        'supports_probability': False,
        'model_type': 'ensemble',
        'task_type': 'regression'
    }