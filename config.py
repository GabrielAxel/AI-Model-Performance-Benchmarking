import json
import yaml
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, field, asdict
from enum import Enum


class TaskType(Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    OBJECT_DETECTION = "object_detection"
    NLP = "nlp"
    COMPUTER_VISION = "computer_vision"


@dataclass
class ModelConfig:
    name: str
    model_path: str
    model_type: str
    load_function: str
    predict_function: str
    preprocessing_function: Optional[str] = None
    task_type: str = "classification"
    description: Optional[str] = None
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetConfig:
    name: str
    path: str
    loader_function: str
    task_type: str
    test_split: Optional[str] = "test"
    validation_split: Optional[str] = "validation"
    preprocessing_required: bool = False
    description: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricsConfig:
    classification_metrics: List[str] = field(default_factory=lambda: [
        "accuracy", "precision", "recall", "f1_score", "roc_auc"
    ])
    regression_metrics: List[str] = field(default_factory=lambda: [
        "mse", "rmse", "mae", "r2", "mape"
    ])
    performance_metrics: List[str] = field(default_factory=lambda: [
        "predictions_per_second", "latency_p95", "memory_usage"
    ])
    custom_metrics: List[str] = field(default_factory=list)


@dataclass
class BenchmarkConfig:
    models: List[Dict[str, Any]]
    datasets: List[str]
    metrics: List[str]
    output_dir: str = "benchmark_results"
    log_level: str = "INFO"
    random_seed: int = 42
    num_runs: int = 1
    batch_size: int = 32
    timeout_seconds: int = 3600
    
    # Report configuration
    generate_plots: bool = True
    generate_html_report: bool = True
    generate_json_report: bool = True
    generate_csv_summary: bool = True
    
    # Statistical analysis configuration
    confidence_level: float = 0.95
    significance_threshold: float = 0.05
    
    # Resource monitoring
    monitor_memory: bool = True
    monitor_gpu_usage: bool = False
    
    # Advanced options
    parallel_execution: bool = False
    max_workers: int = 4
    cache_predictions: bool = True
    
    @classmethod
    def from_file(cls, config_path: str) -> 'BenchmarkConfig':
        """Load configuration from JSON or YAML file"""
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
                config_data = yaml.safe_load(f)
            else:
                config_data = json.load(f)
        
        return cls(**config_data)
    
    def save_to_file(self, config_path: str):
        """Save configuration to JSON or YAML file"""
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        config_data = asdict(self)
        
        with open(config_path, 'w') as f:
            if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
                yaml.safe_dump(config_data, f, indent=2)
            else:
                json.dump(config_data, f, indent=2)
    
    def validate(self) -> List[str]:
        """Validate configuration and return list of validation errors"""
        errors = []
        
        # Validate models
        if not self.models:
            errors.append("At least one model must be specified")
        
        for i, model in enumerate(self.models):
            if 'name' not in model:
                errors.append(f"Model {i}: 'name' is required")
            if 'model_path' not in model:
                errors.append(f"Model {i}: 'model_path' is required")
            if 'load_function' not in model:
                errors.append(f"Model {i}: 'load_function' is required")
            if 'predict_function' not in model:
                errors.append(f"Model {i}: 'predict_function' is required")
        
        # Validate datasets
        if not self.datasets:
            errors.append("At least one dataset must be specified")
        
        # Validate metrics
        if not self.metrics:
            errors.append("At least one metric must be specified")
        
        # Validate numeric parameters
        if self.num_runs <= 0:
            errors.append("num_runs must be positive")
        
        if self.batch_size <= 0:
            errors.append("batch_size must be positive")
        
        if not 0 < self.confidence_level < 1:
            errors.append("confidence_level must be between 0 and 1")
        
        if not 0 < self.significance_threshold < 1:
            errors.append("significance_threshold must be between 0 and 1")
        
        return errors
    
    def get_metrics_for_task(self, task_type: str) -> List[str]:
        """Get appropriate metrics for a given task type"""
        metrics_config = MetricsConfig()
        
        if task_type.lower() == "classification":
            base_metrics = metrics_config.classification_metrics
        elif task_type.lower() == "regression":
            base_metrics = metrics_config.regression_metrics
        else:
            base_metrics = ["accuracy"]  # Default fallback
        
        # Always include performance metrics
        all_metrics = base_metrics + metrics_config.performance_metrics
        
        # Filter to only include metrics that are in the config
        return [metric for metric in all_metrics if metric in self.metrics]


class ConfigurationManager:
    """Utility class for managing benchmark configurations"""
    
    @staticmethod
    def create_default_config() -> BenchmarkConfig:
        """Create a default configuration"""
        return BenchmarkConfig(
            models=[
                {
                    "name": "baseline_model",
                    "model_path": "models/baseline.py",
                    "model_type": "sklearn",
                    "load_function": "load_model",
                    "predict_function": "predict",
                    "task_type": "classification"
                },
                {
                    "name": "research_model",
                    "model_path": "models/research.py",
                    "model_type": "custom",
                    "load_function": "load_model",
                    "predict_function": "predict",
                    "task_type": "classification"
                }
            ],
            datasets=["iris", "wine"],
            metrics=[
                "accuracy", "precision", "recall", "f1_score",
                "predictions_per_second", "latency_p95"
            ]
        )
    
    @staticmethod
    def create_classification_config(
        research_model_path: str,
        baseline_models: List[Dict[str, str]],
        datasets: List[str]
    ) -> BenchmarkConfig:
        """Create a configuration for classification tasks"""
        
        models = []
        
        # Add research model
        models.append({
            "name": "research_model",
            "model_path": research_model_path,
            "model_type": "custom",
            "load_function": "load_model",
            "predict_function": "predict",
            "task_type": "classification"
        })
        
        # Add baseline models
        for baseline in baseline_models:
            models.append({
                **baseline,
                "task_type": "classification"
            })
        
        return BenchmarkConfig(
            models=models,
            datasets=datasets,
            metrics=[
                "accuracy", "precision", "recall", "f1_score", "roc_auc",
                "precision_macro", "recall_macro", "f1_macro",
                "predictions_per_second", "latency_p95", "latency_p99"
            ]
        )
    
    @staticmethod
    def create_regression_config(
        research_model_path: str,
        baseline_models: List[Dict[str, str]],
        datasets: List[str]
    ) -> BenchmarkConfig:
        """Create a configuration for regression tasks"""
        
        models = []
        
        # Add research model
        models.append({
            "name": "research_model",
            "model_path": research_model_path,
            "model_type": "custom",
            "load_function": "load_model",
            "predict_function": "predict",
            "task_type": "regression"
        })
        
        # Add baseline models
        for baseline in baseline_models:
            models.append({
                **baseline,
                "task_type": "regression"
            })
        
        return BenchmarkConfig(
            models=models,
            datasets=datasets,
            metrics=[
                "mse", "rmse", "mae", "r2", "mape",
                "predictions_per_second", "latency_p95", "latency_p99"
            ]
        )
    
    @staticmethod
    def create_nlp_config(
        research_model_path: str,
        baseline_models: List[Dict[str, str]],
        datasets: List[str],
        task_type: str = "classification"
    ) -> BenchmarkConfig:
        """Create a configuration for NLP tasks"""
        
        models = []
        
        # Add research model
        models.append({
            "name": "research_model",
            "model_path": research_model_path,
            "model_type": "transformers",
            "load_function": "load_model",
            "predict_function": "predict",
            "preprocessing_function": "preprocess_text",
            "task_type": task_type
        })
        
        # Add baseline models
        for baseline in baseline_models:
            models.append({
                **baseline,
                "task_type": task_type,
                "preprocessing_function": "preprocess_text"
            })
        
        if task_type == "classification":
            metrics = [
                "accuracy", "precision", "recall", "f1_score", "roc_auc",
                "precision_macro", "recall_macro", "f1_macro",
                "predictions_per_second", "latency_p95"
            ]
        else:  # regression or other
            metrics = [
                "mse", "rmse", "mae", "r2",
                "predictions_per_second", "latency_p95"
            ]
        
        return BenchmarkConfig(
            models=models,
            datasets=datasets,
            metrics=metrics
        )
    
    @staticmethod
    def validate_model_files(config: BenchmarkConfig) -> Dict[str, List[str]]:
        """Validate that all model files exist and are accessible"""
        validation_results = {}
        
        for model in config.models:
            model_name = model['name']
            model_path = Path(model['model_path'])
            
            errors = []
            
            if not model_path.exists():
                errors.append(f"Model file does not exist: {model_path}")
            elif not model_path.is_file():
                errors.append(f"Model path is not a file: {model_path}")
            else:
                # Try to validate the required functions exist
                try:
                    import importlib.util
                    spec = importlib.util.spec_from_file_location("test_module", model_path)
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    
                    if not hasattr(module, model['load_function']):
                        errors.append(f"Load function '{model['load_function']}' not found in {model_path}")
                    
                    if not hasattr(module, model['predict_function']):
                        errors.append(f"Predict function '{model['predict_function']}' not found in {model_path}")
                    
                    if model.get('preprocessing_function') and not hasattr(module, model['preprocessing_function']):
                        errors.append(f"Preprocessing function '{model['preprocessing_function']}' not found in {model_path}")
                        
                except Exception as e:
                    errors.append(f"Error loading model file: {str(e)}")
            
            validation_results[model_name] = errors
        
        return validation_results