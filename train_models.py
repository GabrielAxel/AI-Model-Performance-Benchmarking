#!/usr/bin/env python3
"""
Script to train all models before benchmarking
This ensures models are properly trained on the training data
"""

import sys
import argparse
from pathlib import Path
import importlib.util
import pickle
import logging

from data_loader import DataLoader
from config import BenchmarkConfig


def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def load_model_module(model_path: str):
    """Load a model module from file path"""
    spec = importlib.util.spec_from_file_location("model_module", model_path)
    model_module = importlib.util.module_from_spec(spec)
    sys.modules["model_module"] = model_module
    spec.loader.exec_module(model_module)
    return model_module


def train_and_save_model(model_config: dict, dataset_name: str, data_loader: DataLoader, logger):
    """Train a model and save it"""
    logger.info(f"Training {model_config['name']} on {dataset_name}")
    
    try:
        # Load model module
        model_module = load_model_module(model_config['model_path'])
        
        # Load untrained model
        model = model_module.load_model()
        
        # Load training data
        X_train, y_train = data_loader.load_dataset(dataset_name, 'train')
        
        # Apply preprocessing if needed
        if model_config.get('preprocessing_function'):
            preprocess_fn = getattr(model_module, model_config['preprocessing_function'])
            X_train = preprocess_fn(X_train)
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Save trained model
        model_dir = Path("trained_models") / dataset_name
        model_dir.mkdir(parents=True, exist_ok=True)
        
        model_file = model_dir / f"{model_config['name']}.pkl"
        with open(model_file, 'wb') as f:
            pickle.dump(model, f)
        
        logger.info(f"Saved trained model: {model_file}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to train {model_config['name']}: {str(e)}")
        return False


def update_model_paths(config: BenchmarkConfig, logger):
    """Update model paths to point to trained models"""
    logger.info("Creating updated configuration with trained model paths")
    
    # Create new model configs that load from pickle files
    updated_models = []
    
    for model_config in config.models:
        for dataset_name in config.datasets:
            updated_model = model_config.copy()
            updated_model['name'] = f"{model_config['name']}_{dataset_name}"
            updated_model['original_path'] = updated_model['model_path']
            updated_model['model_path'] = f"trained_models/{dataset_name}/{model_config['name']}.pkl"
            updated_model['load_function'] = 'load_trained_model'
            updated_model['predict_function'] = 'predict_trained_model'
            
            updated_models.append(updated_model)
    
    # Save updated config
    config.models = [
        {
            'name': model['name'],
            'model_path': model['model_path'],
            'model_type': 'trained',
            'load_function': 'load_trained_model',
            'predict_function': 'predict_trained_model',
            'task_type': model['task_type']
        }
        for model in updated_models
    ]
    
    config.save_to_file("config_trained.json")
    logger.info("Saved updated configuration: config_trained.json")


def create_trained_model_loader():
    """Create a generic loader for trained models"""
    loader_code = '''
import pickle
import numpy as np


def load_trained_model():
    """This will be replaced by the actual model path in the config"""
    pass


def predict_trained_model(model, X):
    """Make predictions with a trained model"""
    return model.predict(X)


def load_model_from_path(model_path):
    """Load a trained model from pickle file"""
    with open(model_path, 'rb') as f:
        return pickle.load(f)
'''
    
    with open("trained_model_loader.py", 'w') as f:
        f.write(loader_code)


def main():
    parser = argparse.ArgumentParser(description="Train models for benchmarking")
    parser.add_argument("--config", required=True, help="Path to benchmark configuration")
    parser.add_argument("--dataset", help="Train only for specific dataset")
    parser.add_argument("--model", help="Train only specific model")
    
    args = parser.parse_args()
    
    logger = setup_logging()
    
    # Load configuration
    config = BenchmarkConfig.from_file(args.config)
    data_loader = DataLoader()
    
    # Filter models and datasets if specified
    models_to_train = config.models
    if args.model:
        models_to_train = [m for m in models_to_train if m['name'] == args.model]
    
    datasets_to_use = config.datasets
    if args.dataset:
        datasets_to_use = [args.dataset]
    
    # Train all models
    trained_count = 0
    total_count = 0
    
    for model_config in models_to_train:
        for dataset_name in datasets_to_use:
            total_count += 1
            if train_and_save_model(model_config, dataset_name, data_loader, logger):
                trained_count += 1
    
    logger.info(f"Training complete: {trained_count}/{total_count} models trained successfully")
    
    # Create trained model loader
    create_trained_model_loader()
    
    print(f"Training complete! Trained {trained_count}/{total_count} models.")
    print("You can now run benchmarks using the trained models.")
    print("To benchmark with trained models, you'll need to update your model configs")
    print("to point to the pickle files in the trained_models/ directory.")


if __name__ == "__main__":
    main()