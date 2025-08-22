import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, Union, List
import json
import pickle
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_diabetes, load_boston
from sklearn.model_selection import train_test_split
import logging


class DataLoader:
    """Utility class for loading various types of datasets"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.dataset_registry = {
            'iris': self._load_iris,
            'wine': self._load_wine,
            'breast_cancer': self._load_breast_cancer,
            'diabetes': self._load_diabetes,
            'boston': self._load_boston,
        }
        
    def load_dataset(self, dataset_name: str, split: str = 'test') -> Tuple[np.ndarray, np.ndarray]:
        """
        Load a dataset by name and return the specified split
        
        Args:
            dataset_name: Name of the dataset to load
            split: Which split to return ('train', 'test', 'validation', 'all')
            
        Returns:
            Tuple of (X, y) arrays
        """
        if dataset_name in self.dataset_registry:
            return self.dataset_registry[dataset_name](split)
        else:
            # Try to load as a custom dataset
            return self._load_custom_dataset(dataset_name, split)
    
    def _load_iris(self, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load the Iris dataset"""
        data = load_iris()
        return self._split_data(data.data, data.target, split)
    
    def _load_wine(self, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load the Wine dataset"""
        data = load_wine()
        return self._split_data(data.data, data.target, split)
    
    def _load_breast_cancer(self, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load the Breast Cancer dataset"""
        data = load_breast_cancer()
        return self._split_data(data.data, data.target, split)
    
    def _load_diabetes(self, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load the Diabetes dataset (regression)"""
        data = load_diabetes()
        return self._split_data(data.data, data.target, split)
    
    def _load_boston(self, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load the Boston Housing dataset (regression)"""
        try:
            data = load_boston()
            return self._split_data(data.data, data.target, split)
        except ImportError:
            # Boston dataset has been removed from sklearn
            self.logger.warning("Boston dataset not available in this sklearn version")
            # Generate synthetic data as fallback
            np.random.seed(42)
            X = np.random.randn(506, 13)
            y = np.random.randn(506)
            return self._split_data(X, y, split)
    
    def _split_data(self, X: np.ndarray, y: np.ndarray, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Split data into train/test/validation sets"""
        if split == 'all':
            return X, y
        
        # First split: 60% train, 40% temp
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.4, random_state=42, stratify=y if len(np.unique(y)) < 20 else None
        )
        
        # Second split: split temp into 20% test, 20% validation
        X_test, X_val, y_test, y_val = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, 
            stratify=y_temp if len(np.unique(y_temp)) < 20 else None
        )
        
        if split == 'train':
            return X_train, y_train
        elif split == 'test':
            return X_test, y_test
        elif split == 'validation':
            return X_val, y_val
        else:
            raise ValueError(f"Unknown split: {split}")
    
    def _load_custom_dataset(self, dataset_path: str, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load a custom dataset from file"""
        dataset_path = Path(dataset_path)
        
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")
        
        # Determine file format and load accordingly
        if dataset_path.suffix.lower() == '.csv':
            return self._load_csv_dataset(dataset_path, split)
        elif dataset_path.suffix.lower() == '.json':
            return self._load_json_dataset(dataset_path, split)
        elif dataset_path.suffix.lower() == '.pkl' or dataset_path.suffix.lower() == '.pickle':
            return self._load_pickle_dataset(dataset_path, split)
        elif dataset_path.suffix.lower() == '.npz':
            return self._load_npz_dataset(dataset_path, split)
        else:
            raise ValueError(f"Unsupported dataset format: {dataset_path.suffix}")
    
    def _load_csv_dataset(self, dataset_path: Path, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load dataset from CSV file"""
        df = pd.read_csv(dataset_path)
        
        # Assume last column is target, rest are features
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        
        return self._split_data(X, y, split)
    
    def _load_json_dataset(self, dataset_path: Path, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load dataset from JSON file"""
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        
        # Expected format: {"X": [[...], [...]], "y": [...]}
        if 'X' in data and 'y' in data:
            X = np.array(data['X'])
            y = np.array(data['y'])
            return self._split_data(X, y, split)
        else:
            raise ValueError("JSON dataset must contain 'X' and 'y' keys")
    
    def _load_pickle_dataset(self, dataset_path: Path, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load dataset from pickle file"""
        with open(dataset_path, 'rb') as f:
            data = pickle.load(f)
        
        # Expected format: (X, y) tuple or {"X": X, "y": y} dict
        if isinstance(data, tuple) and len(data) == 2:
            X, y = data
        elif isinstance(data, dict) and 'X' in data and 'y' in data:
            X, y = data['X'], data['y']
        else:
            raise ValueError("Pickle dataset must contain (X, y) tuple or {'X': X, 'y': y} dict")
        
        return self._split_data(np.array(X), np.array(y), split)
    
    def _load_npz_dataset(self, dataset_path: Path, split: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load dataset from NPZ file"""
        data = np.load(dataset_path)
        
        if 'X' in data and 'y' in data:
            X, y = data['X'], data['y']
            return self._split_data(X, y, split)
        else:
            raise ValueError("NPZ dataset must contain 'X' and 'y' arrays")
    
    def get_dataset_info(self, dataset_name: str) -> Dict[str, Any]:
        """Get information about a dataset"""
        X, y = self.load_dataset(dataset_name, 'all')
        
        # Determine task type
        unique_targets = len(np.unique(y))
        if unique_targets <= 20 and np.all(y == y.astype(int)):
            task_type = "classification"
        else:
            task_type = "regression"
        
        info = {
            'name': dataset_name,
            'n_samples': len(X),
            'n_features': X.shape[1],
            'n_targets': unique_targets,
            'task_type': task_type,
            'feature_range': {
                'min': float(np.min(X)),
                'max': float(np.max(X)),
                'mean': float(np.mean(X)),
                'std': float(np.std(X))
            }
        }
        
        if task_type == "classification":
            info['class_distribution'] = {
                str(label): int(count) for label, count in zip(*np.unique(y, return_counts=True))
            }
            info['class_balance'] = float(np.min(np.bincount(y.astype(int))) / np.max(np.bincount(y.astype(int))))
        else:
            info['target_range'] = {
                'min': float(np.min(y)),
                'max': float(np.max(y)),
                'mean': float(np.mean(y)),
                'std': float(np.std(y))
            }
        
        return info
    
    def register_dataset(self, name: str, loader_function):
        """Register a custom dataset loader"""
        self.dataset_registry[name] = loader_function
    
    def list_available_datasets(self) -> List[str]:
        """List all available datasets"""
        return list(self.dataset_registry.keys())


class DataPreprocessor:
    """Utility class for data preprocessing"""
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
    
    def normalize_features(self, X: np.ndarray, fit: bool = True) -> np.ndarray:
        """Normalize features to [0, 1] range"""
        if fit:
            self.feature_min = np.min(X, axis=0)
            self.feature_max = np.max(X, axis=0)
            self.feature_range = self.feature_max - self.feature_min
            # Avoid division by zero
            self.feature_range[self.feature_range == 0] = 1
        
        return (X - self.feature_min) / self.feature_range
    
    def standardize_features(self, X: np.ndarray, fit: bool = True) -> np.ndarray:
        """Standardize features to have mean=0 and std=1"""
        if fit:
            self.feature_mean = np.mean(X, axis=0)
            self.feature_std = np.std(X, axis=0)
            # Avoid division by zero
            self.feature_std[self.feature_std == 0] = 1
        
        return (X - self.feature_mean) / self.feature_std
    
    def encode_labels(self, y: np.ndarray, fit: bool = True) -> np.ndarray:
        """Encode string labels to integers"""
        if fit:
            self.label_encoder = {label: idx for idx, label in enumerate(np.unique(y))}
            self.inverse_label_encoder = {idx: label for label, idx in self.label_encoder.items()}
        
        if isinstance(y[0], str):
            return np.array([self.label_encoder[label] for label in y])
        else:
            return y
    
    def create_synthetic_dataset(self, 
                                n_samples: int = 1000,
                                n_features: int = 20,
                                n_classes: int = 2,
                                task_type: str = "classification",
                                noise: float = 0.1,
                                random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        """Create a synthetic dataset for testing"""
        np.random.seed(random_state)
        
        if task_type == "classification":
            from sklearn.datasets import make_classification
            X, y = make_classification(
                n_samples=n_samples,
                n_features=n_features,
                n_classes=n_classes,
                n_redundant=0,
                n_informative=min(n_features, n_classes * 2),
                random_state=random_state,
                flip_y=noise
            )
        elif task_type == "regression":
            from sklearn.datasets import make_regression
            X, y = make_regression(
                n_samples=n_samples,
                n_features=n_features,
                noise=noise * 100,
                random_state=random_state
            )
        else:
            raise ValueError(f"Unsupported task type: {task_type}")
        
        return X, y


class DatasetValidator:
    """Utility class for validating datasets"""
    
    @staticmethod
    def validate_dataset(X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Validate a dataset and return validation results"""
        validation_results = {
            'is_valid': True,
            'warnings': [],
            'errors': [],
            'info': {}
        }
        
        # Check basic properties
        if len(X) != len(y):
            validation_results['errors'].append("X and y have different number of samples")
            validation_results['is_valid'] = False
        
        # Check for missing values
        if np.any(np.isnan(X)):
            validation_results['warnings'].append("X contains NaN values")
        
        if np.any(np.isnan(y)):
            validation_results['warnings'].append("y contains NaN values")
        
        # Check for infinite values
        if np.any(np.isinf(X)):
            validation_results['warnings'].append("X contains infinite values")
        
        if np.any(np.isinf(y)):
            validation_results['warnings'].append("y contains infinite values")
        
        # Check feature variance
        feature_vars = np.var(X, axis=0)
        zero_var_features = np.sum(feature_vars == 0)
        if zero_var_features > 0:
            validation_results['warnings'].append(f"{zero_var_features} features have zero variance")
        
        # Check class balance (if classification)
        unique_targets = np.unique(y)
        if len(unique_targets) <= 20 and np.all(y == y.astype(int)):
            # Assume classification
            class_counts = np.bincount(y.astype(int))
            min_class_size = np.min(class_counts)
            max_class_size = np.max(class_counts)
            balance_ratio = min_class_size / max_class_size
            
            validation_results['info']['task_type'] = 'classification'
            validation_results['info']['class_balance_ratio'] = balance_ratio
            
            if balance_ratio < 0.1:
                validation_results['warnings'].append("Severe class imbalance detected")
            elif balance_ratio < 0.5:
                validation_results['warnings'].append("Moderate class imbalance detected")
        else:
            validation_results['info']['task_type'] = 'regression'
        
        # Check dataset size
        if len(X) < 100:
            validation_results['warnings'].append("Dataset is very small (< 100 samples)")
        
        validation_results['info']['n_samples'] = len(X)
        validation_results['info']['n_features'] = X.shape[1]
        validation_results['info']['n_unique_targets'] = len(unique_targets)
        
        return validation_results