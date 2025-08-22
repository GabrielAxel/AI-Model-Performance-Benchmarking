# AI Model Performance Benchmarking Tool

A comprehensive benchmarking framework for comparing AI model performance against existing solutions, with automatic report generation and statistical analysis.

## Features

- **Multi-Model Comparison**: Compare research models against multiple baseline models
- **Comprehensive Metrics**: Support for classification, regression, and performance metrics
- **Statistical Analysis**: Statistical significance testing and effect size calculation
- **Rich Reporting**: Generate HTML reports with visualizations, JSON exports, and CSV summaries
- **Flexible Configuration**: YAML/JSON configuration files for easy setup
- **Multiple Data Formats**: Support for CSV, JSON, pickle, NPZ, and built-in datasets
- **Performance Profiling**: Memory usage and latency monitoring
- **Extensible**: Easy to add custom metrics, datasets, and models

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd AI-Model-Performance-Benchmarking
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Basic Usage

1. **Train your models** (optional but recommended):
```bash
python train_models.py --config config_examples/classification_benchmark.json
```

2. **Run benchmark**:
```bash
python benchmark.py --config config_examples/classification_benchmark.json --output results/
```

3. **View results**:
Open `results/comparison_report.html` in your browser to see the comprehensive benchmark report.

## Configuration

### Example Classification Configuration

```json
{
  "models": [
    {
      "name": "research_model",
      "model_path": "models/research_classifier.py",
      "model_type": "custom",
      "load_function": "load_model",
      "predict_function": "predict",
      "preprocessing_function": "preprocess",
      "task_type": "classification"
    }
  ],
  "datasets": ["iris", "wine", "breast_cancer"],
  "metrics": ["accuracy", "f1_score", "precision", "recall", "latency_p95"],
  "output_dir": "results/",
  "num_runs": 3
}
```

### Model Implementation

Models should implement the following interface:

```python
def load_model():
    \"\"\"Load and return the model\"\"\"
    return model

def predict(model, X):
    \"\"\"Make predictions\"\"\"
    return model.predict(X)

def preprocess(X):  # Optional
    \"\"\"Preprocess input data\"\"\"
    return processed_X
```

## Supported Metrics

### Classification Metrics
- Accuracy
- Precision (binary, macro, micro)
- Recall (binary, macro, micro)
- F1-score (binary, macro, micro)
- ROC AUC

### Regression Metrics
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R² Score
- Mean Absolute Percentage Error (MAPE)

### Performance Metrics
- Predictions per second
- Latency percentiles (P50, P95, P99)
- Memory usage

## Datasets

### Built-in Datasets
- `iris`: Iris flower classification
- `wine`: Wine classification
- `breast_cancer`: Breast cancer classification
- `diabetes`: Diabetes regression
- `boston`: Boston housing regression

### Custom Datasets
Supported formats:
- **CSV**: Last column as target, rest as features
- **JSON**: `{"X": [[...]], "y": [...]}`
- **Pickle**: `(X, y)` tuple or `{"X": X, "y": y}` dict
- **NPZ**: Arrays named "X" and "y"

## Report Generation

The tool generates multiple report formats:

### HTML Report
- Interactive visualizations
- Statistical significance analysis
- Model ranking comparisons
- Performance vs efficiency trade-offs

### JSON Report
- Detailed results for programmatic access
- All metrics and statistical tests
- Raw benchmark data

### CSV Summary
- Model rankings
- Key performance metrics
- Easy to import into other tools

## Advanced Usage

### Custom Metrics

Add custom metrics by extending the `MetricsCalculator` class:

```python
def _custom_metric(self, y_true, y_pred):
    # Your metric implementation
    return score

# Register the metric
metrics_calculator.available_metrics['custom_metric'] = metrics_calculator._custom_metric
```

### Custom Datasets

Register custom dataset loaders:

```python
def custom_loader(split):
    # Load your data
    return X, y

data_loader.register_dataset('my_dataset', custom_loader)
```

### Parallel Execution

Enable parallel model evaluation:

```json
{
  "parallel_execution": true,
  "max_workers": 4
}
```

## Examples

### Classification Benchmark
```bash
python benchmark.py --config config_examples/classification_benchmark.json
```

### Regression Benchmark
```bash
python benchmark.py --config config_examples/regression_benchmark.yaml
```

### Specific Models/Datasets
```bash
python benchmark.py --config config.json --models research_model baseline_rf --datasets iris wine
```

## Directory Structure

```
AI-Model-Performance-Benchmarking/
├── benchmark.py              # Main benchmarking script
├── metrics.py                # Metrics calculation
├── comparison.py             # Model comparison engine
├── report_generator.py       # Report generation
├── config.py                 # Configuration management
├── data_loader.py            # Data loading utilities
├── train_models.py           # Model training script
├── requirements.txt          # Dependencies
├── config_examples/          # Example configurations
│   ├── classification_benchmark.json
│   └── regression_benchmark.yaml
├── models/                   # Example model implementations
│   ├── research_classifier.py
│   ├── baseline_rf.py
│   └── baseline_svm.py
└── results/                  # Output directory (created)
    ├── comparison_report.html
    ├── benchmark_results.json
    └── summary.csv
```

## API Reference

### BenchmarkConfig
Configuration class for benchmark settings.

### ModelBenchmarker
Main benchmarking class that orchestrates the entire process.

### MetricsCalculator
Handles all metric calculations with support for custom metrics.

### ModelComparator
Performs statistical comparisons between models.

### ReportGenerator
Generates comprehensive reports with visualizations.

### DataLoader
Handles loading and preprocessing of various dataset formats.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Support

For questions and support:
- Open an issue on GitHub
- Check the documentation
- Review example configurations

## Changelog

### v1.0.0
- Initial release
- Support for classification and regression benchmarks
- HTML, JSON, and CSV report generation
- Statistical significance testing
- Built-in dataset support
- Comprehensive metrics library# AI-Model-Performance-Benchmarking
