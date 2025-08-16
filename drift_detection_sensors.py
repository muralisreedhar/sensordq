import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
from typing import Dict, Any, Optional, List
import warnings
warnings.filterwarnings("ignore")

def sensor_data_drift_detection(
    df_current: pd.DataFrame,
    df_reference: Optional[pd.DataFrame] = None,
    historical_stats: Optional[Dict] = None,
    drift_threshold: float = 0.1
) -> Dict[str, Any]:
    """
    Detect data drift by comparing current data against reference data or historical statistics.
    Separates gradual drift detection from sudden change detection.
    
    Parameters:
    -----------
    df_current : pd.DataFrame
        Current data file
    df_reference : pd.DataFrame, optional
        Reference data (e.g., yesterday's file) for sudden change detection
    historical_stats : Dict, optional
        Pre-computed historical statistics for gradual drift detection
    drift_threshold : float
        Threshold for flagging significant drift (default: 0.1)
    """
    features = {}
    
    # === SUDDEN CHANGE DETECTION (vs immediate reference) ===
    if df_reference is not None:
        sudden_features = _detect_sudden_changes(df_current, df_reference, drift_threshold)
        features.update(sudden_features)
    else:
        features.update(_get_sudden_change_defaults())
    
    # === GRADUAL DRIFT DETECTION (vs historical baseline) ===
    if historical_stats is not None:
        drift_features = _detect_gradual_drift(df_current, historical_stats, drift_threshold)
        features.update(drift_features)
    else:
        features.update(_get_gradual_drift_defaults())
    
    # === DISTRIBUTION COMPARISON METRICS ===
    distribution_features = _analyze_distribution_changes(df_current, df_reference)
    features.update(distribution_features)
    
    # === STATISTICAL TEST RESULTS ===
    if df_reference is not None:
        test_features = _perform_statistical_tests(df_current, df_reference)
        features.update(test_features)
    else:
        features.update(_get_statistical_test_defaults())
    
    # Ensure all values are JSON-serializable
    for k, v in features.items():
        if pd.isna(v) or np.isinf(v):
            features[k] = 0.0
        elif isinstance(v, (np.integer, np.int64, np.int32)):
            features[k] = int(v)
        elif isinstance(v, (np.floating, np.float64, np.float32)):
            features[k] = float(v)
    
    return features


def _detect_sudden_changes(
    df_current: pd.DataFrame,
    df_reference: pd.DataFrame,
    threshold: float
) -> Dict[str, Any]:
    """Detect sudden changes between current and reference data"""
    features = {}
    
    # === SCHEMA CHANGES ===
    curr_cols = set(df_current.columns)
    ref_cols = set(df_reference.columns)
    
    features.update({
        'drift_sudden_cols_added': int(len(curr_cols - ref_cols)),
        'drift_sudden_cols_removed': int(len(ref_cols - curr_cols)),
        'drift_sudden_cols_changed_pct': float(len(curr_cols.symmetric_difference(ref_cols)) / len(ref_cols)) if ref_cols else 0.0
    })
    
    # === SIZE CHANGES ===
    row_change_pct = ((df_current.shape[0] - df_reference.shape[0]) / df_reference.shape[0]) if df_reference.shape[0] > 0 else 0.0
    col_change_pct = ((df_current.shape[1] - df_reference.shape[1]) / df_reference.shape[1]) if df_reference.shape[1] > 0 else 0.0
    
    features.update({
        'drift_sudden_row_change_pct': float(row_change_pct),
        'drift_sudden_col_change_pct': float(col_change_pct),
        'drift_sudden_size_flag': int(abs(row_change_pct) > threshold or abs(col_change_pct) > threshold)
    })
    
    # === MISSING DATA CHANGES ===
    curr_nulls_pct = df_current.isnull().sum().sum() / (df_current.shape[0] * df_current.shape[1]) if df_current.shape[0] * df_current.shape[1] > 0 else 0
    ref_nulls_pct = df_reference.isnull().sum().sum() / (df_reference.shape[0] * df_reference.shape[1]) if df_reference.shape[0] * df_reference.shape[1] > 0 else 0
    
    null_change = abs(curr_nulls_pct - ref_nulls_pct)
    features.update({
        'drift_sudden_null_change_pct': float(null_change),
        'drift_sudden_null_flag': int(null_change > threshold)
    })
    
    # === DATA TYPE CHANGES ===
    common_cols = curr_cols.intersection(ref_cols)
    dtype_changes = 0
    
    for col in common_cols:
        if df_current[col].dtype != df_reference[col].dtype:
            dtype_changes += 1
    
    features.update({
        'drift_sudden_dtype_changes': int(dtype_changes),
        'drift_sudden_dtype_change_pct': float(dtype_changes / len(common_cols)) if common_cols else 0.0
    })
    
    return features


def _detect_gradual_drift(
    df_current: pd.DataFrame,
    historical_stats: Dict,
    threshold: float
) -> Dict[str, Any]:
    """Detect gradual drift against historical baseline statistics"""
    features = {}
    
    # This assumes historical_stats contains pre-computed baseline statistics
    # Structure: {'column_name': {'mean': X, 'std': Y, 'quantiles': {...}, etc.}}
    
    numeric_cols = df_current.select_dtypes(include=[np.number])
    
    if numeric_cols.empty:
        return _get_gradual_drift_defaults()
    
    drift_scores = []
    significant_drifts = 0
    
    for col in numeric_cols.columns:
        col_stats = historical_stats.get(col, {})
        if not col_stats:
            continue
        
        current_data = numeric_cols[col].dropna()
        if len(current_data) == 0:
            continue
        
        # Calculate drift score based on multiple metrics
        drift_score = 0.0
        
        # Mean drift
        historical_mean = col_stats.get('mean', current_data.mean())
        if col_stats.get('std', 1) > 0:
            mean_drift = abs(current_data.mean() - historical_mean) / col_stats.get('std', 1)
            drift_score += mean_drift
        
        # Standard deviation drift
        historical_std = col_stats.get('std', current_data.std())
        if historical_std > 0:
            std_drift = abs(current_data.std() - historical_std) / historical_std
            drift_score += std_drift
        
        # Quantile drift (using median as example)
        historical_median = col_stats.get('median', current_data.median())
        if col_stats.get('iqr', 1) > 0:
            median_drift = abs(current_data.median() - historical_median) / col_stats.get('iqr', 1)
            drift_score += median_drift
        
        drift_scores.append(drift_score)
        
        if drift_score > threshold * 3:  # Threshold scaled for combined metrics
            significant_drifts += 1
    
    if drift_scores:
        features.update({
            'drift_gradual_avg_score': float(np.mean(drift_scores)),
            'drift_gradual_max_score': float(np.max(drift_scores)),
            'drift_gradual_significant_cols': int(significant_drifts),
            'drift_gradual_significant_pct': float(significant_drifts / len(drift_scores))
        })
    else:
        features.update(_get_gradual_drift_defaults())
    
    return features


def _analyze_distribution_changes(
    df_current: pd.DataFrame,
    df_reference: Optional[pd.DataFrame]
) -> Dict[str, Any]:
    """Analyze changes in data distributions using various distance metrics"""
    features = {}
    
    if df_reference is None:
        return {
            'drift_dist_js_divergence_avg': 0.0,
            'drift_dist_js_divergence_max': 0.0,
            'drift_dist_wasserstein_avg': 0.0,
            'drift_dist_wasserstein_max': 0.0,
            'drift_dist_ks_pvalue_min': 1.0,
            'drift_dist_significant_changes': 0
        }
    
    numeric_cols_curr = df_current.select_dtypes(include=[np.number])
    numeric_cols_ref = df_reference.select_dtypes(include=[np.number])
    
    common_numeric_cols = set(numeric_cols_curr.columns).intersection(set(numeric_cols_ref.columns))
    
    if not common_numeric_cols:
        return {
            'drift_dist_js_divergence_avg': 0.0,
            'drift_dist_js_divergence_max': 0.0,
            'drift_dist_wasserstein_avg': 0.0,
            'drift_dist_wasserstein_max': 0.0,
            'drift_dist_ks_pvalue_min': 1.0,
            'drift_dist_significant_changes': 0
        }
    
    js_divergences = []
    wasserstein_distances = []
    ks_pvalues = []
    
    for col in list(common_numeric_cols)[:5]:  # Limit for efficiency
        curr_data = numeric_cols_curr[col].dropna()
        ref_data = numeric_cols_ref[col].dropna()
        
        if len(curr_data) < 10 or len(ref_data) < 10:
            continue
        
        try:
            # Jensen-Shannon divergence (requires probability distributions)
            curr_hist, bins = np.histogram(curr_data, bins=20, density=True)
            ref_hist, _ = np.histogram(ref_data, bins=bins, density=True)
            
            # Normalize to probability distributions
            curr_prob = curr_hist / curr_hist.sum() if curr_hist.sum() > 0 else curr_hist
            ref_prob = ref_hist / ref_hist.sum() if ref_hist.sum() > 0 else ref_hist
            
            # Add small epsilon to avoid log(0)
            epsilon = 1e-10
            curr_prob = curr_prob + epsilon
            ref_prob = ref_prob + epsilon
            
            js_div = jensenshannon(curr_prob, ref_prob)
            if not np.isnan(js_div):
                js_divergences.append(float(js_div))
            
            # Wasserstein distance (Earth Mover's Distance)
            wasserstein_dist = stats.wasserstein_distance(curr_data, ref_data)
            wasserstein_distances.append(float(wasserstein_dist))
            
            # Kolmogorov-Smirnov test
            ks_stat, ks_pvalue = stats.ks_2samp(curr_data, ref_data)
            ks_pvalues.append(float(ks_pvalue))
            
        except Exception:
            # Skip if any calculation fails
            continue
    
    # Aggregate results
    if js_divergences:
        features['drift_dist_js_divergence_avg'] = float(np.mean(js_divergences))
        features['drift_dist_js_divergence_max'] = float(np.max(js_divergences))
    else:
        features['drift_dist_js_divergence_avg'] = 0.0
        features['drift_dist_js_divergence_max'] = 0.0
    
    if wasserstein_distances:
        features['drift_dist_wasserstein_avg'] = float(np.mean(wasserstein_distances))
        features['drift_dist_wasserstein_max'] = float(np.max(wasserstein_distances))
    else:
        features['drift_dist_wasserstein_avg'] = 0.0
        features['drift_dist_wasserstein_max'] = 0.0
    
    if ks_pvalues:
        features['drift_dist_ks_pvalue_min'] = float(np.min(ks_pvalues))
        # Count significant changes (p < 0.05)
        features['drift_dist_significant_changes'] = int(sum(1 for p in ks_pvalues if p < 0.05))
    else:
        features['drift_dist_ks_pvalue_min'] = 1.0
        features['drift_dist_significant_changes'] = 0
    
    return features


def _perform_statistical_tests(
    df_current: pd.DataFrame,
    df_reference: pd.DataFrame
) -> Dict[str, Any]:
    """Perform various statistical tests to detect significant changes"""
    features = {}
    
    numeric_cols_curr = df_current.select_dtypes(include=[np.number])
    numeric_cols_ref = df_reference.select_dtypes(include=[np.number])
    
    common_cols = set(numeric_cols_curr.columns).intersection(set(numeric_cols_ref.columns))
    
    if not common_cols:
        return _get_statistical_test_defaults()
    
    # Mann-Whitney U test (non-parametric test for different distributions)
    mannwhitney_pvalues = []
    # Levene's test (test for equal variances)
    levene_pvalues = []
    
    for col in list(common_cols)[:5]:  # Limit for efficiency
        curr_data = numeric_cols_curr[col].dropna()
        ref_data = numeric_cols_ref[col].dropna()
        
        if len(curr_data) < 5 or len(ref_data) < 5:
            continue
        
        try:
            # Mann-Whitney U test
            mw_stat, mw_pvalue = stats.mannwhitneyu(curr_data, ref_data, alternative='two-sided')
            mannwhitney_pvalues.append(float(mw_pvalue))
            
            # Levene's test for equal variances
            levene_stat, levene_pvalue = stats.levene(curr_data, ref_data)
            levene_pvalues.append(float(levene_pvalue))
            
        except Exception:
            continue
    
    # Aggregate test results
    if mannwhitney_pvalues:
        features.update({
            'drift_test_mannwhitney_pvalue_min': float(np.min(mannwhitney_pvalues)),
            'drift_test_mannwhitney_significant': int(sum(1 for p in mannwhitney_pvalues if p < 0.05))
        })
    
    if levene_pvalues:
        features.update({
            'drift_test_levene_pvalue_min': float(np.min(levene_pvalues)),
            'drift_test_levene_significant': int(sum(1 for p in levene_pvalues if p < 0.05))
        })
    
    # Default values if no tests performed
    features.setdefault('drift_test_mannwhitney_pvalue_min', 1.0)
    features.setdefault('drift_test_mannwhitney_significant', 0)
    features.setdefault('drift_test_levene_pvalue_min', 1.0)
    features.setdefault('drift_test_levene_significant', 0)
    
    return features


def _get_sudden_change_defaults() -> Dict[str, Any]:
    """Default values for sudden change detection when no reference data available"""
    return {
        'drift_sudden_cols_added': 0,
        'drift_sudden_cols_removed': 0,
        'drift_sudden_cols_changed_pct': 0.0,
        'drift_sudden_row_change_pct': 0.0,
        'drift_sudden_col_change_pct': 0.0,
        'drift_sudden_size_flag': 0,
        'drift_sudden_null_change_pct': 0.0,
        'drift_sudden_null_flag': 0,
        'drift_sudden_dtype_changes': 0,
        'drift_sudden_dtype_change_pct': 0.0
    }


def _get_gradual_drift_defaults() -> Dict[str, Any]:
    """Default values for gradual drift detection when no historical stats available"""
    return {
        'drift_gradual_avg_score': 0.0,
        'drift_gradual_max_score': 0.0,
        'drift_gradual_significant_cols': 0,
        'drift_gradual_significant_pct': 0.0
    }


def _get_statistical_test_defaults() -> Dict[str, Any]:
    """Default values for statistical tests when no reference data available"""
    return {
        'drift_test_mannwhitney_pvalue_min': 1.0,
        'drift_test_mannwhitney_significant': 0,
        'drift_test_levene_pvalue_min': 1.0,
        'drift_test_levene_significant': 0
    }


def compute_historical_baseline_stats(
    historical_files: Dict[str, pd.DataFrame],
    lookback_days: int = 30
) -> Dict[str, Dict[str, Any]]:
    """
    Compute baseline statistics from historical data for gradual drift detection.
    
    Parameters:
    -----------
    historical_files : Dict[str, pd.DataFrame]
        Dictionary of historical files
    lookback_days : int
        Number of days to look back for baseline computation
        
    Returns:
    --------
    Dict mapping column names to their baseline statistics
    """
    # This function would be called periodically to update baseline stats
    # For now, providing structure that can be implemented
    
    baseline_stats = {}
    
    # Collect all numeric data from historical files
    all_data = {}
    
    for filename, df in historical_files.items():
        numeric_cols = df.select_dtypes(include=[np.number])
        
        for col in numeric_cols.columns:
            if col not in all_data:
                all_data[col] = []
            all_data[col].extend(numeric_cols[col].dropna().tolist())
    
    # Compute baseline statistics for each column
    for col, values in all_data.items():
        if len(values) < 10:  # Minimum data requirement
            continue
        
        values_array = np.array(values)
        q25, q50, q75 = np.percentile(values_array, [25, 50, 75])
        
        baseline_stats[col] = {
            'mean': float(np.mean(values_array)),
            'std': float(np.std(values_array)),
            'median': float(q50),
            'q25': float(q25),
            'q75': float(q75),
            'iqr': float(q75 - q25),
            'min': float(np.min(values_array)),
            'max': float(np.max(values_array)),
            'count': len(values_array)
        }
    
    return baseline_stats


def calculate_population_stability_index(
    current_data: pd.Series,
    reference_data: pd.Series,
    bins: int = 10
) -> float:
    """
    Calculate Population Stability Index (PSI) between current and reference data.
    PSI is commonly used in credit risk modeling to detect data drift.
    
    PSI < 0.1: No significant change
    0.1 <= PSI < 0.2: Some change, monitor
    PSI >= 0.2: Significant change, investigate
    """
    try:
        # Remove NaN values
        current_clean = current_data.dropna()
        reference_clean = reference_data.dropna()
        
        if len(current_clean) == 0 or len(reference_clean) == 0:
            return 0.0
        
        # Create bins based on reference data quantiles
        _, bin_edges = pd.qcut(reference_clean, q=bins, retbins=True, duplicates='drop')
        
        # Calculate frequencies for both datasets
        current_freq, _ = np.histogram(current_clean, bins=bin_edges)
        reference_freq, _ = np.histogram(reference_clean, bins=bin_edges)
        
        # Convert to proportions
        current_prop = current_freq / current_freq.sum()
        reference_prop = reference_freq / reference_freq.sum()
        
        # Add small epsilon to avoid log(0)
        epsilon = 1e-6
        current_prop = np.where(current_prop == 0, epsilon, current_prop)
        reference_prop = np.where(reference_prop == 0, epsilon, reference_prop)
        
        # Calculate PSI
        psi = np.sum((current_prop - reference_prop) * np.log(current_prop / reference_prop))
        
        return float(psi)
        
    except Exception:
        return 0.0