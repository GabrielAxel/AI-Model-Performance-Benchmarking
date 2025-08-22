"""
Example research classifier implementation
This demonstrates how to structure a model file for the benchmarking system
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def load_model():
    """
    Load and return the research model
    This function will be called by the benchmarking framework
    """
    # Example: A more sophisticated classifier with feature engineering
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced'
        ))
    ])
    
    return model


def predict(model, X):
    """
    Make predictions using the model
    
    Args:
        model: The loaded model
        X: Input features
        
    Returns:
        Predictions array
    """
    return model.predict(X)


def predict_proba(model, X):
    """
    Make probability predictions using the model
    
    Args:
        model: The loaded model
        X: Input features
        
    Returns:
        Probability predictions array
    """
    return model.predict_proba(X)


def preprocess(X):
    """
    Preprocessing function for the research model
    
    Args:
        X: Raw input features
        
    Returns:
        Preprocessed features
    """
    # Example preprocessing: add polynomial features
    from sklearn.preprocessing import PolynomialFeatures
    
    # Add interaction terms for first few features
    if X.shape[1] >= 2:
        poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
        X_poly = poly.fit_transform(X[:, :min(3, X.shape[1])])
        
        # Combine with original features
        X_enhanced = np.concatenate([X, X_poly[:, X.shape[1]:]], axis=1)
        return X_enhanced
    
    return X


def get_feature_importance(model):
    """
    Get feature importance from the trained model
    
    Args:
        model: The trained model
        
    Returns:
        Feature importance array
    """
    if hasattr(model.named_steps['classifier'], 'feature_importances_'):
        return model.named_steps['classifier'].feature_importances_
    return None


def get_model_info():
    """
    Return information about this model
    
    Returns:
        Dictionary with model information
    """
    return {
        'name': 'Research Classifier',
        'version': '1.0',
        'description': 'Advanced Random Forest with feature engineering',
        'author': 'Research Team',
        'requires_preprocessing': True,
        'supports_probability': True,
        'model_type': 'ensemble',
        'task_type': 'classification'
    }