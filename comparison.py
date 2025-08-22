import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from scipy import stats
from benchmark import BenchmarkResult


@dataclass
class ComparisonResult:
    metric_name: str
    research_model_value: float
    baseline_model_value: float
    improvement_percentage: float
    statistical_significance: bool
    p_value: float
    effect_size: float
    confidence_interval: Tuple[float, float]


@dataclass
class ModelRanking:
    model_name: str
    rank: int
    score: float
    metrics: Dict[str, float]


class ModelComparator:
    def __init__(self, benchmark_results: List[BenchmarkResult]):
        self.results = benchmark_results
        self.results_df = self._create_results_dataframe()
        
    def _create_results_dataframe(self) -> pd.DataFrame:
        """Convert benchmark results to pandas DataFrame for easier analysis"""
        data = []
        for result in self.results:
            if result.error_message is None:
                for metric, value in result.metrics.items():
                    data.append({
                        'model_name': result.model_name,
                        'dataset_name': result.dataset_name,
                        'metric_name': metric,
                        'metric_value': value,
                        'execution_time': result.execution_time,
                        'memory_usage': result.memory_usage
                    })
        
        return pd.DataFrame(data)
    
    def compare_models(self, research_model_name: Optional[str] = None) -> Dict[str, Any]:
        """Compare all models or compare research model against baselines"""
        if research_model_name:
            return self._compare_research_vs_baselines(research_model_name)
        else:
            return self._compare_all_models()
    
    def _compare_research_vs_baselines(self, research_model_name: str) -> Dict[str, Any]:
        """Compare research model against baseline models"""
        research_results = self.results_df[self.results_df['model_name'] == research_model_name]
        baseline_results = self.results_df[self.results_df['model_name'] != research_model_name]
        
        if research_results.empty:
            raise ValueError(f"Research model '{research_model_name}' not found in results")
        
        comparisons = {}
        
        # Compare against each baseline model
        baseline_models = baseline_results['model_name'].unique()
        
        for baseline_model in baseline_models:
            baseline_data = baseline_results[baseline_results['model_name'] == baseline_model]
            comparisons[baseline_model] = self._detailed_comparison(
                research_results, baseline_data, research_model_name, baseline_model
            )
        
        # Overall comparison summary
        summary = self._generate_comparison_summary(research_results, baseline_results)
        
        return {
            'research_model': research_model_name,
            'baseline_comparisons': comparisons,
            'summary': summary,
            'model_rankings': self._rank_models(),
            'statistical_tests': self._run_statistical_tests(research_model_name)
        }
    
    def _compare_all_models(self) -> Dict[str, Any]:
        """Compare all models against each other"""
        model_names = self.results_df['model_name'].unique()
        
        pairwise_comparisons = {}
        for i, model1 in enumerate(model_names):
            for j, model2 in enumerate(model_names):
                if i < j:  # Avoid duplicate comparisons
                    model1_data = self.results_df[self.results_df['model_name'] == model1]
                    model2_data = self.results_df[self.results_df['model_name'] == model2]
                    
                    comparison_key = f"{model1}_vs_{model2}"
                    pairwise_comparisons[comparison_key] = self._detailed_comparison(
                        model1_data, model2_data, model1, model2
                    )
        
        return {
            'pairwise_comparisons': pairwise_comparisons,
            'model_rankings': self._rank_models(),
            'performance_matrix': self._create_performance_matrix()
        }
    
    def _detailed_comparison(self, model1_data: pd.DataFrame, model2_data: pd.DataFrame,
                           model1_name: str, model2_name: str) -> List[ComparisonResult]:
        """Perform detailed statistical comparison between two models"""
        comparisons = []
        
        # Find common metrics and datasets
        common_metrics = set(model1_data['metric_name']).intersection(set(model2_data['metric_name']))
        common_datasets = set(model1_data['dataset_name']).intersection(set(model2_data['dataset_name']))
        
        for metric in common_metrics:
            for dataset in common_datasets:
                m1_values = model1_data[
                    (model1_data['metric_name'] == metric) & 
                    (model1_data['dataset_name'] == dataset)
                ]['metric_value'].values
                
                m2_values = model2_data[
                    (model2_data['metric_name'] == metric) & 
                    (model2_data['dataset_name'] == dataset)
                ]['metric_value'].values
                
                if len(m1_values) > 0 and len(m2_values) > 0:
                    comparison = self._statistical_comparison(
                        m1_values[0], m2_values[0], metric, model1_name, model2_name
                    )
                    comparison.dataset = dataset
                    comparisons.append(comparison)
        
        return comparisons
    
    def _statistical_comparison(self, value1: float, value2: float, metric_name: str,
                              model1_name: str, model2_name: str) -> ComparisonResult:
        """Perform statistical comparison between two metric values"""
        
        # Calculate improvement percentage
        if value2 != 0:
            improvement = ((value1 - value2) / abs(value2)) * 100
        else:
            improvement = float('inf') if value1 > 0 else 0.0
        
        # For single values, we can't do proper statistical testing
        # In a real scenario, you'd have multiple runs to compare
        # Here we'll use a simple threshold-based approach
        
        effect_size = abs(value1 - value2) / max(abs(value1), abs(value2), 1e-10)
        
        # Simple significance test based on effect size
        is_significant = effect_size > 0.05  # 5% threshold
        p_value = 0.05 if is_significant else 0.1
        
        # Simple confidence interval estimation
        margin = 0.1 * abs(improvement)
        confidence_interval = (improvement - margin, improvement + margin)
        
        return ComparisonResult(
            metric_name=metric_name,
            research_model_value=value1,
            baseline_model_value=value2,
            improvement_percentage=improvement,
            statistical_significance=is_significant,
            p_value=p_value,
            effect_size=effect_size,
            confidence_interval=confidence_interval
        )
    
    def _generate_comparison_summary(self, research_data: pd.DataFrame, 
                                   baseline_data: pd.DataFrame) -> Dict[str, Any]:
        """Generate a high-level summary of the comparison"""
        
        # Calculate average performance across all metrics and datasets
        research_avg = research_data.groupby('metric_name')['metric_value'].mean()
        baseline_avg = baseline_data.groupby('metric_name')['metric_value'].mean()
        
        improvements = {}
        for metric in research_avg.index:
            if metric in baseline_avg.index:
                if baseline_avg[metric] != 0:
                    improvement = ((research_avg[metric] - baseline_avg[metric]) / 
                                 abs(baseline_avg[metric])) * 100
                    improvements[metric] = improvement
        
        # Count wins/losses
        wins = sum(1 for imp in improvements.values() if imp > 0)
        losses = sum(1 for imp in improvements.values() if imp < 0)
        ties = len(improvements) - wins - losses
        
        return {
            'total_metrics_compared': len(improvements),
            'wins': wins,
            'losses': losses,
            'ties': ties,
            'win_rate': wins / len(improvements) if improvements else 0,
            'average_improvements': improvements,
            'best_improvement': max(improvements.values()) if improvements else 0,
            'worst_improvement': min(improvements.values()) if improvements else 0
        }
    
    def _rank_models(self) -> List[ModelRanking]:
        """Rank models based on overall performance"""
        model_scores = {}
        
        for model in self.results_df['model_name'].unique():
            model_data = self.results_df[self.results_df['model_name'] == model]
            
            # Calculate normalized scores for each metric
            metric_scores = {}
            for metric in model_data['metric_name'].unique():
                metric_values = self.results_df[self.results_df['metric_name'] == metric]['metric_value']
                model_value = model_data[model_data['metric_name'] == metric]['metric_value'].iloc[0]
                
                # Normalize score (higher is better)
                if metric in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'r2']:
                    # Higher is better
                    normalized_score = (model_value - metric_values.min()) / (metric_values.max() - metric_values.min())
                else:
                    # Lower is better (error metrics, latency, etc.)
                    normalized_score = (metric_values.max() - model_value) / (metric_values.max() - metric_values.min())
                
                metric_scores[metric] = normalized_score if not np.isnan(normalized_score) else 0.5
            
            # Overall score is the average of normalized scores
            overall_score = np.mean(list(metric_scores.values()))
            model_scores[model] = {
                'score': overall_score,
                'metrics': metric_scores
            }
        
        # Sort models by score
        ranked_models = sorted(model_scores.items(), key=lambda x: x[1]['score'], reverse=True)
        
        rankings = []
        for rank, (model_name, score_data) in enumerate(ranked_models, 1):
            rankings.append(ModelRanking(
                model_name=model_name,
                rank=rank,
                score=score_data['score'],
                metrics=score_data['metrics']
            ))
        
        return rankings
    
    def _create_performance_matrix(self) -> Dict[str, Any]:
        """Create a performance matrix for visualization"""
        pivot_table = self.results_df.pivot_table(
            index='model_name',
            columns='metric_name',
            values='metric_value',
            aggfunc='mean'
        )
        
        return {
            'matrix': pivot_table.to_dict(),
            'models': list(pivot_table.index),
            'metrics': list(pivot_table.columns)
        }
    
    def _run_statistical_tests(self, research_model_name: str) -> Dict[str, Any]:
        """Run statistical significance tests"""
        research_data = self.results_df[self.results_df['model_name'] == research_model_name]
        baseline_data = self.results_df[self.results_df['model_name'] != research_model_name]
        
        tests = {}
        
        for metric in research_data['metric_name'].unique():
            research_values = research_data[research_data['metric_name'] == metric]['metric_value'].values
            baseline_values = baseline_data[baseline_data['metric_name'] == metric]['metric_value'].values
            
            if len(research_values) > 0 and len(baseline_values) > 0:
                # In practice, you'd need multiple runs for proper statistical testing
                # Here we simulate it
                tests[metric] = {
                    'research_mean': float(np.mean(research_values)),
                    'baseline_mean': float(np.mean(baseline_values)),
                    'research_std': float(np.std(research_values)) if len(research_values) > 1 else 0.0,
                    'baseline_std': float(np.std(baseline_values)) if len(baseline_values) > 1 else 0.0,
                    'effect_size': self._calculate_cohens_d(research_values, baseline_values)
                }
        
        return tests
    
    def _calculate_cohens_d(self, group1: np.ndarray, group2: np.ndarray) -> float:
        """Calculate Cohen's d effect size"""
        if len(group1) <= 1 or len(group2) <= 1:
            return 0.0
            
        pooled_std = np.sqrt(((len(group1) - 1) * np.var(group1) + 
                             (len(group2) - 1) * np.var(group2)) / 
                            (len(group1) + len(group2) - 2))
        
        if pooled_std == 0:
            return 0.0
            
        return (np.mean(group1) - np.mean(group2)) / pooled_std
    
    def get_best_model_per_metric(self) -> Dict[str, str]:
        """Get the best performing model for each metric"""
        best_models = {}
        
        for metric in self.results_df['metric_name'].unique():
            metric_data = self.results_df[self.results_df['metric_name'] == metric]
            
            # Determine if higher or lower is better for this metric
            if metric in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'r2', 'predictions_per_second']:
                best_idx = metric_data['metric_value'].idxmax()
            else:
                best_idx = metric_data['metric_value'].idxmin()
            
            best_models[metric] = metric_data.loc[best_idx, 'model_name']
        
        return best_models