import numpy as np
from typing import Dict, List, Any, Optional, Union
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score,
    classification_report, confusion_matrix
)
import time
from functools import wraps


class MetricsCalculator:
    def __init__(self, metrics_config: List[str]):
        self.metrics_config = metrics_config
        self.available_metrics = {
            # Classification metrics
            'accuracy': self._accuracy,
            'precision': self._precision,
            'recall': self._recall,
            'f1_score': self._f1_score,
            'roc_auc': self._roc_auc,
            'precision_macro': self._precision_macro,
            'recall_macro': self._recall_macro,
            'f1_macro': self._f1_macro,
            'precision_micro': self._precision_micro,
            'recall_micro': self._recall_micro,
            'f1_micro': self._f1_micro,
            
            # Regression metrics
            'mse': self._mse,
            'rmse': self._rmse,
            'mae': self._mae,
            'r2': self._r2,
            'mape': self._mape,
            
            # Performance metrics
            'predictions_per_second': self._predictions_per_second,
            'latency_p50': self._latency_p50,
            'latency_p95': self._latency_p95,
            'latency_p99': self._latency_p99,
        }
        
        self.prediction_times = []
    
    def calculate_all_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                            prediction_times: Optional[List[float]] = None) -> Dict[str, float]:
        if prediction_times:
            self.prediction_times = prediction_times
            
        metrics = {}
        
        for metric_name in self.metrics_config:
            if metric_name in self.available_metrics:
                try:
                    value = self.available_metrics[metric_name](y_true, y_pred)
                    metrics[metric_name] = float(value)
                except Exception as e:
                    print(f"Warning: Could not calculate {metric_name}: {str(e)}")
                    metrics[metric_name] = np.nan
            else:
                print(f"Warning: Unknown metric {metric_name}")
        
        return metrics
    
    def _accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return accuracy_score(y_true, y_pred)
    
    def _precision(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return precision_score(y_true, y_pred, average='binary', zero_division=0)
    
    def _recall(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return recall_score(y_true, y_pred, average='binary', zero_division=0)
    
    def _f1_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return f1_score(y_true, y_pred, average='binary', zero_division=0)
    
    def _roc_auc(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if len(np.unique(y_true)) == 2:
            return roc_auc_score(y_true, y_pred)
        else:
            return roc_auc_score(y_true, y_pred, multi_class='ovr', average='macro')
    
    def _precision_macro(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return precision_score(y_true, y_pred, average='macro', zero_division=0)
    
    def _recall_macro(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return recall_score(y_true, y_pred, average='macro', zero_division=0)
    
    def _f1_macro(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    def _precision_micro(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return precision_score(y_true, y_pred, average='micro', zero_division=0)
    
    def _recall_micro(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return recall_score(y_true, y_pred, average='micro', zero_division=0)
    
    def _f1_micro(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return f1_score(y_true, y_pred, average='micro', zero_division=0)
    
    def _mse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return mean_squared_error(y_true, y_pred)
    
    def _rmse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    def _mae(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return mean_absolute_error(y_true, y_pred)
    
    def _r2(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return r2_score(y_true, y_pred)
    
    def _mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        epsilon = 1e-10
        return np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100
    
    def _predictions_per_second(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if not self.prediction_times:
            return 0.0
        total_time = sum(self.prediction_times)
        return len(y_pred) / total_time if total_time > 0 else 0.0
    
    def _latency_p50(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if not self.prediction_times:
            return 0.0
        return np.percentile(self.prediction_times, 50) * 1000  # ms
    
    def _latency_p95(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if not self.prediction_times:
            return 0.0
        return np.percentile(self.prediction_times, 95) * 1000  # ms
    
    def _latency_p99(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if not self.prediction_times:
            return 0.0
        return np.percentile(self.prediction_times, 99) * 1000  # ms
    
    def generate_detailed_report(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
        """Generate a detailed classification report including confusion matrix"""
        try:
            # Basic metrics
            metrics = self.calculate_all_metrics(y_true, y_pred)
            
            # Classification report
            if self._is_classification_task(y_true):
                class_report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
                conf_matrix = confusion_matrix(y_true, y_pred).tolist()
                
                return {
                    'metrics': metrics,
                    'classification_report': class_report,
                    'confusion_matrix': conf_matrix,
                    'task_type': 'classification'
                }
            else:
                return {
                    'metrics': metrics,
                    'task_type': 'regression'
                }
                
        except Exception as e:
            return {
                'metrics': metrics,
                'error': str(e),
                'task_type': 'unknown'
            }
    
    def _is_classification_task(self, y_true: np.ndarray) -> bool:
        """Determine if this is a classification or regression task"""
        unique_values = np.unique(y_true)
        
        # If all values are integers and there are fewer than 50 unique values, assume classification
        if np.all(y_true == y_true.astype(int)) and len(unique_values) < 50:
            return True
        
        # If all values are 0 or 1, assume binary classification
        if np.all(np.isin(y_true, [0, 1])):
            return True
            
        return False


class PerformanceProfiler:
    """Utility class for profiling model performance in detail"""
    
    def __init__(self):
        self.batch_times = []
        self.memory_usage = []
    
    def profile_prediction(self, predict_fn, X_batch: np.ndarray) -> tuple:
        """Profile a single prediction batch"""
        start_memory = self._get_memory_usage()
        start_time = time.time()
        
        predictions = predict_fn(X_batch)
        
        end_time = time.time()
        end_memory = self._get_memory_usage()
        
        batch_time = end_time - start_time
        memory_delta = end_memory - start_memory
        
        self.batch_times.append(batch_time)
        self.memory_usage.append(memory_delta)
        
        return predictions, batch_time, memory_delta
    
    def profile_model(self, predict_fn, X_test: np.ndarray, batch_size: int = 32) -> Dict[str, Any]:
        """Profile model performance across multiple batches"""
        self.batch_times = []
        self.memory_usage = []
        
        all_predictions = []
        
        for i in range(0, len(X_test), batch_size):
            batch = X_test[i:i + batch_size]
            predictions, batch_time, memory_delta = self.profile_prediction(predict_fn, batch)
            all_predictions.extend(predictions)
        
        return {
            'predictions': np.array(all_predictions),
            'batch_times': self.batch_times,
            'memory_usage': self.memory_usage,
            'total_time': sum(self.batch_times),
            'avg_batch_time': np.mean(self.batch_times),
            'std_batch_time': np.std(self.batch_times),
            'throughput': len(X_test) / sum(self.batch_times),
            'peak_memory': max(self.memory_usage) if self.memory_usage else 0,
        }
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB"""
        try:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024
        except ImportError:
            return 0.0