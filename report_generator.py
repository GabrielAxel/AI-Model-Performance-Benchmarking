import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional
from jinja2 import Template
from datetime import datetime
import base64
from io import BytesIO


class ReportGenerator:
    def __init__(self, config):
        self.config = config
        self.report_data = {}
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
    def generate_report(self, comparison_data: Dict[str, Any], output_path: str):
        """Generate a comprehensive benchmark report"""
        self.report_data = comparison_data
        
        # Create output directory
        output_dir = Path(output_path).parent
        output_dir.mkdir(exist_ok=True)
        
        # Generate visualizations
        plots = self._generate_all_plots()
        
        # Generate HTML report
        html_content = self._generate_html_report(plots)
        
        # Save HTML report
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        # Generate additional formats
        self._generate_json_report(output_dir / "detailed_results.json")
        self._generate_csv_summary(output_dir / "summary.csv")
        
        print(f"Report generated successfully: {output_path}")
    
    def _generate_all_plots(self) -> Dict[str, str]:
        """Generate all visualization plots and return as base64 strings"""
        plots = {}
        
        # Model performance comparison plot
        plots['performance_comparison'] = self._plot_performance_comparison()
        
        # Metric improvement radar chart
        plots['improvement_radar'] = self._plot_improvement_radar()
        
        # Statistical significance heatmap
        plots['significance_heatmap'] = self._plot_significance_heatmap()
        
        # Model ranking plot
        plots['model_ranking'] = self._plot_model_ranking()
        
        # Performance vs efficiency scatter plot
        plots['performance_efficiency'] = self._plot_performance_vs_efficiency()
        
        # Metric distribution plots
        plots['metric_distributions'] = self._plot_metric_distributions()
        
        return plots
    
    def _plot_performance_comparison(self) -> str:
        """Create a performance comparison bar chart"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        if 'model_rankings' in self.report_data:
            rankings = self.report_data['model_rankings']
            
            models = [r.model_name for r in rankings]
            scores = [r.score for r in rankings]
            
            bars = ax.bar(models, scores, color=plt.cm.viridis(np.linspace(0, 1, len(models))))
            
            ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
            ax.set_xlabel('Models', fontsize=12)
            ax.set_ylabel('Overall Performance Score', fontsize=12)
            ax.set_ylim(0, 1)
            
            # Add value labels on bars
            for bar, score in zip(bars, scores):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{score:.3f}', ha='center', va='bottom')
            
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
        
        return self._plot_to_base64(fig)
    
    def _plot_improvement_radar(self) -> str:
        """Create a radar chart showing improvements across metrics"""
        if 'summary' not in self.report_data:
            return ""
            
        summary = self.report_data['summary']
        improvements = summary.get('average_improvements', {})
        
        if not improvements:
            return ""
        
        # Prepare data for radar chart
        metrics = list(improvements.keys())
        values = [improvements[metric] for metric in metrics]
        
        # Number of variables
        N = len(metrics)
        
        # What will be the angle of each axis in the plot? (we divide the plot / number of variable)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # Complete the circle
        
        # Add the first value to the end to complete the circle
        values += values[:1]
        
        # Initialize the plot
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        # Plot the line
        ax.plot(angles, values, 'o-', linewidth=2, label='Research Model vs Baselines')
        ax.fill(angles, values, alpha=0.25)
        
        # Add labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_title('Performance Improvement by Metric', fontsize=16, fontweight='bold', y=1.08)
        
        # Add a horizontal line at y=0
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        
        return self._plot_to_base64(fig)
    
    def _plot_significance_heatmap(self) -> str:
        """Create a heatmap showing statistical significance of improvements"""
        if 'baseline_comparisons' not in self.report_data:
            return ""
        
        # Prepare data for heatmap
        comparisons = self.report_data['baseline_comparisons']
        
        if not comparisons:
            return ""
        
        # Extract data for heatmap
        models = list(comparisons.keys())
        all_metrics = set()
        
        for model_comparisons in comparisons.values():
            for comp in model_comparisons:
                all_metrics.add(comp.metric_name)
        
        all_metrics = sorted(list(all_metrics))
        
        # Create significance matrix
        significance_matrix = np.zeros((len(models), len(all_metrics)))
        
        for i, model in enumerate(models):
            model_comparisons = comparisons[model]
            for comp in model_comparisons:
                j = all_metrics.index(comp.metric_name)
                significance_matrix[i, j] = 1 if comp.statistical_significance else 0
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(12, 8))
        
        sns.heatmap(significance_matrix, 
                   xticklabels=all_metrics,
                   yticklabels=models,
                   annot=True,
                   cmap='RdYlGn',
                   cbar_kws={'label': 'Statistical Significance'},
                   ax=ax)
        
        ax.set_title('Statistical Significance of Improvements', fontsize=16, fontweight='bold')
        ax.set_xlabel('Metrics', fontsize=12)
        ax.set_ylabel('Baseline Models', fontsize=12)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        return self._plot_to_base64(fig)
    
    def _plot_model_ranking(self) -> str:
        """Create a horizontal bar chart showing model rankings"""
        if 'model_rankings' not in self.report_data:
            return ""
        
        rankings = self.report_data['model_rankings']
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        models = [r.model_name for r in rankings]
        scores = [r.score for r in rankings]
        ranks = [r.rank for r in rankings]
        
        # Create horizontal bar chart
        bars = ax.barh(range(len(models)), scores, color=plt.cm.viridis(np.linspace(0, 1, len(models))))
        
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([f"{rank}. {model}" for rank, model in zip(ranks, models)])
        ax.set_xlabel('Overall Performance Score', fontsize=12)
        ax.set_title('Model Performance Rankings', fontsize=16, fontweight='bold')
        
        # Add score labels
        for i, (bar, score) in enumerate(zip(bars, scores)):
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{score:.3f}', ha='left', va='center')
        
        ax.set_xlim(0, 1)
        plt.tight_layout()
        
        return self._plot_to_base64(fig)
    
    def _plot_performance_vs_efficiency(self) -> str:
        """Create a scatter plot of performance vs efficiency metrics"""
        # This would require extracting performance and efficiency metrics
        # For now, create a placeholder
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Placeholder data - in practice, extract from actual results
        models = ['Model A', 'Model B', 'Model C', 'Research Model']
        performance = [0.85, 0.78, 0.82, 0.88]
        efficiency = [120, 95, 110, 105]  # predictions per second
        
        scatter = ax.scatter(efficiency, performance, s=100, alpha=0.7, c=range(len(models)), cmap='viridis')
        
        for i, model in enumerate(models):
            ax.annotate(model, (efficiency[i], performance[i]), 
                       xytext=(5, 5), textcoords='offset points')
        
        ax.set_xlabel('Efficiency (Predictions/sec)', fontsize=12)
        ax.set_ylabel('Performance Score', fontsize=12)
        ax.set_title('Performance vs Efficiency Trade-off', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        return self._plot_to_base64(fig)
    
    def _plot_metric_distributions(self) -> str:
        """Create box plots showing metric distributions across models"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        # Sample metrics for demonstration
        metrics = ['accuracy', 'f1_score', 'latency_p95', 'memory_usage']
        
        for i, metric in enumerate(metrics):
            if i < len(axes):
                # Placeholder data - in practice, extract from actual results
                data = [np.random.normal(0.8, 0.05, 10) for _ in range(3)]
                
                axes[i].boxplot(data, labels=['Baseline 1', 'Baseline 2', 'Research'])
                axes[i].set_title(f'{metric.replace("_", " ").title()} Distribution')
                axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        return self._plot_to_base64(fig)
    
    def _plot_to_base64(self, fig) -> str:
        """Convert matplotlib figure to base64 string"""
        buffer = BytesIO()
        fig.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
        buffer.seek(0)
        plot_data = buffer.getvalue()
        buffer.close()
        plt.close(fig)
        
        return base64.b64encode(plot_data).decode('utf-8')
    
    def _generate_html_report(self, plots: Dict[str, str]) -> str:
        """Generate HTML report with embedded plots"""
        
        html_template = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Model Benchmark Report</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 0 20px rgba(0,0,0,0.1);
        }
        h1, h2, h3 {
            color: #333;
            border-bottom: 2px solid #4CAF50;
            padding-bottom: 10px;
        }
        .summary-box {
            background-color: #e8f5e8;
            padding: 20px;
            border-radius: 5px;
            margin: 20px 0;
            border-left: 5px solid #4CAF50;
        }
        .metric-table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }
        .metric-table th, .metric-table td {
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }
        .metric-table th {
            background-color: #4CAF50;
            color: white;
        }
        .metric-table tr:nth-child(even) {
            background-color: #f2f2f2;
        }
        .plot-container {
            text-align: center;
            margin: 30px 0;
        }
        .plot-container img {
            max-width: 100%;
            height: auto;
            border: 1px solid #ddd;
            border-radius: 5px;
        }
        .improvement {
            color: #4CAF50;
            font-weight: bold;
        }
        .degradation {
            color: #f44336;
            font-weight: bold;
        }
        .neutral {
            color: #ff9800;
            font-weight: bold;
        }
        .footer {
            margin-top: 50px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            font-size: 0.9em;
            color: #666;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>AI Model Benchmark Report</h1>
        <p><strong>Generated on:</strong> {{ generation_date }}</p>
        
        {% if research_model %}
        <div class="summary-box">
            <h3>Executive Summary</h3>
            <p><strong>Research Model:</strong> {{ research_model }}</p>
            {% if summary %}
            <p><strong>Win Rate:</strong> {{ "%.1f"|format(summary.win_rate * 100) }}% ({{ summary.wins }}/{{ summary.total_metrics_compared }} metrics)</p>
            <p><strong>Best Improvement:</strong> {{ "%.2f"|format(summary.best_improvement) }}%</p>
            {% if summary.worst_improvement < 0 %}
            <p><strong>Worst Performance:</strong> {{ "%.2f"|format(summary.worst_improvement) }}%</p>
            {% endif %}
            {% endif %}
        </div>
        {% endif %}
        
        <h2>Model Performance Rankings</h2>
        {% if model_rankings %}
        <table class="metric-table">
            <thead>
                <tr>
                    <th>Rank</th>
                    <th>Model Name</th>
                    <th>Overall Score</th>
                </tr>
            </thead>
            <tbody>
                {% for ranking in model_rankings %}
                <tr>
                    <td>{{ ranking.rank }}</td>
                    <td>{{ ranking.model_name }}</td>
                    <td>{{ "%.4f"|format(ranking.score) }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        {% endif %}
        
        {% if plots.performance_comparison %}
        <div class="plot-container">
            <h3>Performance Comparison</h3>
            <img src="data:image/png;base64,{{ plots.performance_comparison }}" alt="Performance Comparison">
        </div>
        {% endif %}
        
        {% if plots.improvement_radar %}
        <div class="plot-container">
            <h3>Improvement Analysis</h3>
            <img src="data:image/png;base64,{{ plots.improvement_radar }}" alt="Improvement Radar Chart">
        </div>
        {% endif %}
        
        {% if plots.model_ranking %}
        <div class="plot-container">
            <h3>Model Rankings</h3>
            <img src="data:image/png;base64,{{ plots.model_ranking }}" alt="Model Rankings">
        </div>
        {% endif %}
        
        {% if baseline_comparisons %}
        <h2>Detailed Comparison Results</h2>
        {% for baseline_model, comparisons in baseline_comparisons.items() %}
        <h3>vs {{ baseline_model }}</h3>
        <table class="metric-table">
            <thead>
                <tr>
                    <th>Metric</th>
                    <th>Research Model</th>
                    <th>Baseline Model</th>
                    <th>Improvement %</th>
                    <th>Statistical Significance</th>
                </tr>
            </thead>
            <tbody>
                {% for comp in comparisons %}
                <tr>
                    <td>{{ comp.metric_name }}</td>
                    <td>{{ "%.4f"|format(comp.research_model_value) }}</td>
                    <td>{{ "%.4f"|format(comp.baseline_model_value) }}</td>
                    <td class="{% if comp.improvement_percentage > 0 %}improvement{% elif comp.improvement_percentage < 0 %}degradation{% else %}neutral{% endif %}">
                        {{ "%.2f"|format(comp.improvement_percentage) }}%
                    </td>
                    <td>{{ "Yes" if comp.statistical_significance else "No" }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        {% endfor %}
        {% endif %}
        
        {% if plots.significance_heatmap %}
        <div class="plot-container">
            <h3>Statistical Significance Analysis</h3>
            <img src="data:image/png;base64,{{ plots.significance_heatmap }}" alt="Statistical Significance Heatmap">
        </div>
        {% endif %}
        
        {% if plots.performance_efficiency %}
        <div class="plot-container">
            <h3>Performance vs Efficiency Trade-off</h3>
            <img src="data:image/png;base64,{{ plots.performance_efficiency }}" alt="Performance vs Efficiency">
        </div>
        {% endif %}
        
        <div class="footer">
            <p>This report was generated by the AI Model Benchmarking Tool.</p>
            <p>For more information about the methodology and metrics used, please refer to the documentation.</p>
        </div>
    </div>
</body>
</html>
        """
        
        template = Template(html_template)
        
        return template.render(
            generation_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            plots=plots,
            **self.report_data
        )
    
    def _generate_json_report(self, output_path: Path):
        """Generate detailed JSON report"""
        with open(output_path, 'w') as f:
            json.dump(self.report_data, f, indent=2, default=str)
    
    def _generate_csv_summary(self, output_path: Path):
        """Generate CSV summary of results"""
        if 'model_rankings' not in self.report_data:
            return
        
        rankings = self.report_data['model_rankings']
        
        # Create summary DataFrame
        summary_data = []
        for ranking in rankings:
            row = {
                'model_name': ranking.model_name,
                'rank': ranking.rank,
                'overall_score': ranking.score
            }
            
            # Add individual metric scores
            for metric, score in ranking.metrics.items():
                row[f'normalized_{metric}'] = score
            
            summary_data.append(row)
        
        df = pd.DataFrame(summary_data)
        df.to_csv(output_path, index=False)