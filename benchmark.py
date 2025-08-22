#!/usr/bin/env python3

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, asdict
import importlib.util
import sys

from metrics import MetricsCalculator
from comparison import ModelComparator
from report_generator import ReportGenerator
from data_loader import DataLoader
from config import BenchmarkConfig


@dataclass
class ModelInfo:
    name: str
    model_path: str
    model_type: str
    load_function: str
    predict_function: str
    preprocessing_function: Optional[str] = None


@dataclass
class BenchmarkResult:
    model_name: str
    dataset_name: str
    metrics: Dict[str, float]
    execution_time: float
    memory_usage: float
    error_message: Optional[str] = None


class ModelBenchmarker:
    def __init__(self, config_path: str):
        self.config = BenchmarkConfig.from_file(config_path)
        self.metrics_calculator = MetricsCalculator(self.config.metrics)
        self.data_loader = DataLoader()
        self.logger = self._setup_logging()
        self.loaded_models = {}
        
    def _setup_logging(self) -> logging.Logger:
        logging.basicConfig(
            level=getattr(logging, self.config.log_level.upper()),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        return logging.getLogger(__name__)
    
    def load_model(self, model_info: ModelInfo) -> Any:
        if model_info.name in self.loaded_models:
            return self.loaded_models[model_info.name]
            
        try:
            # Dynamic model loading
            spec = importlib.util.spec_from_file_location("model_module", model_info.model_path)
            model_module = importlib.util.module_from_spec(spec)
            sys.modules["model_module"] = model_module
            spec.loader.exec_module(model_module)
            
            load_function = getattr(model_module, model_info.load_function)
            model = load_function()
            
            self.loaded_models[model_info.name] = {
                'model': model,
                'module': model_module,
                'info': model_info
            }
            
            self.logger.info(f"Successfully loaded model: {model_info.name}")
            return self.loaded_models[model_info.name]
            
        except Exception as e:
            self.logger.error(f"Failed to load model {model_info.name}: {str(e)}")
            raise
    
    def benchmark_model(self, model_info: ModelInfo, dataset_name: str) -> BenchmarkResult:
        self.logger.info(f"Benchmarking {model_info.name} on {dataset_name}")
        
        try:
            # Load model and data
            loaded_model = self.load_model(model_info)
            model = loaded_model['model']
            model_module = loaded_model['module']
            
            X_test, y_test = self.data_loader.load_dataset(dataset_name, split='test')
            
            # Apply preprocessing if specified
            if model_info.preprocessing_function:
                preprocess_fn = getattr(model_module, model_info.preprocessing_function)
                X_test = preprocess_fn(X_test)
            
            # Get prediction function
            predict_function = getattr(model_module, model_info.predict_function)
            
            # Benchmark execution
            start_time = time.time()
            start_memory = self._get_memory_usage()
            
            predictions = predict_function(model, X_test)
            
            end_time = time.time()
            end_memory = self._get_memory_usage()
            
            execution_time = end_time - start_time
            memory_usage = end_memory - start_memory
            
            # Calculate metrics
            metrics = self.metrics_calculator.calculate_all_metrics(y_test, predictions)
            
            result = BenchmarkResult(
                model_name=model_info.name,
                dataset_name=dataset_name,
                metrics=metrics,
                execution_time=execution_time,
                memory_usage=memory_usage
            )
            
            self.logger.info(f"Completed benchmarking {model_info.name}: {metrics}")
            return result
            
        except Exception as e:
            self.logger.error(f"Error benchmarking {model_info.name}: {str(e)}")
            return BenchmarkResult(
                model_name=model_info.name,
                dataset_name=dataset_name,
                metrics={},
                execution_time=0.0,
                memory_usage=0.0,
                error_message=str(e)
            )
    
    def _get_memory_usage(self) -> float:
        try:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024  # MB
        except ImportError:
            self.logger.warning("psutil not available, memory usage will be 0")
            return 0.0
    
    def run_benchmark_suite(self) -> List[BenchmarkResult]:
        results = []
        
        for model_config in self.config.models:
            model_info = ModelInfo(**model_config)
            
            for dataset_name in self.config.datasets:
                result = self.benchmark_model(model_info, dataset_name)
                results.append(result)
        
        return results
    
    def generate_comparison_report(self, results: List[BenchmarkResult], output_path: str):
        comparator = ModelComparator(results)
        report_generator = ReportGenerator(self.config)
        
        comparison_data = comparator.compare_models()
        report_generator.generate_report(comparison_data, output_path)
        
        self.logger.info(f"Comparison report generated: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="AI Model Performance Benchmarking Tool")
    parser.add_argument("--config", required=True, help="Path to benchmark configuration file")
    parser.add_argument("--output", default="benchmark_report", help="Output directory for reports")
    parser.add_argument("--models", nargs="+", help="Specific models to benchmark (optional)")
    parser.add_argument("--datasets", nargs="+", help="Specific datasets to use (optional)")
    
    args = parser.parse_args()
    
    # Create output directory
    output_path = Path(args.output)
    output_path.mkdir(exist_ok=True)
    
    # Initialize benchmarker
    benchmarker = ModelBenchmarker(args.config)
    
    # Override config if specific models/datasets specified
    if args.models:
        benchmarker.config.models = [m for m in benchmarker.config.models if m['name'] in args.models]
    if args.datasets:
        benchmarker.config.datasets = [d for d in benchmarker.config.datasets if d in args.datasets]
    
    # Run benchmarks
    print("Starting benchmark suite...")
    results = benchmarker.run_benchmark_suite()
    
    # Save raw results
    results_file = output_path / "benchmark_results.json"
    with open(results_file, 'w') as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    
    # Generate comparison report
    report_path = str(output_path / "comparison_report.html")
    benchmarker.generate_comparison_report(results, report_path)
    
    print(f"Benchmarking complete! Results saved to {output_path}")
    print(f"View the comparison report at: {report_path}")


if __name__ == "__main__":
    main()