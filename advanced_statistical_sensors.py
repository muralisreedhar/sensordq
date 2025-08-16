import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, Optional, List
import warnings
warnings.filterwarnings("ignore")

def sensor_advanced_statistical(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Advanced statistical sensors capturing distribution shape, outliers, and data quality patterns.
    Goes beyond basic mean/std to detect subtle distributional anomalies.
    """
    features = {}
    
    # === NUMERIC COLUMN ANALYSIS ===
    numeric_cols = df.select_dtypes(include=[np.number])
    
    if numeric_cols.shape[1] == 0:
        # Provide stable defaults for schema consistency
        return {
            'stat_num_cols': 0,
            'stat_skewness_mean': 0.0, 'stat_skewness_std': 0.0, 'stat_skewness_max': 0.0,
            'stat_kurtosis_mean': 0.0, 'stat_kurtosis_std': 0.0, 'stat_kurtosis_max': 0.0,
            'stat_outliers_iqr_total': 0, 'stat_outliers_zscore_total': 0,
            'stat_outliers_iqr_pct': 0.0, 'stat_outliers_zscore_pct': 0.0,
            'stat_percentile_5': 0.0, 'stat_percentile_95': 0.0, 'stat_percentile_range': 0.0,
            'stat_cv_mean': 0.0, 'stat_cv_std': 0.0,  # coefficient of variation
            'stat_zeros_pct': 0.0, 'stat_negatives_pct': 0.0,
            'stat_unique_ratio_mean': 0.0, 'stat_unique_ratio_std': 0.0,
            'stat_entropy_mean': 0.0, 'stat_entropy_std': 0.0
        }
    
    # Distribution shape metrics
    skewness_vals = numeric_cols.skew(skipna=True).fillna(0)
    kurtosis_vals = numeric_cols.kurtosis(skipna=True).fillna(0)
    
    features.update({
        'stat_num_cols': int(numeric_cols.shape[1]),
        'stat_skewness_mean': float(skewness_vals.mean()),
        'stat_skewness_std': float(skewness_vals.std()) if len(skewness_vals) > 1 else 0.0,
        'stat_skewness_max': float(skewness_vals.abs().max()),
        'stat_kurtosis_mean': float(kurtosis_vals.mean()),
        'stat_kurtosis_std': float(kurtosis_vals.std()) if len(kurtosis_vals) > 1 else 0.0,
        'stat_kurtosis_max': float(kurtosis_vals.abs().max())
    })
    
    # Outlier detection across all numeric columns
    total_outliers_iqr = 0
    total_outliers_zscore = 0
    total_cells = 0
    
    percentiles_5 = []
    percentiles_95 = []
    cvs = []  # coefficient of variation
    unique_ratios = []
    entropies = []
    
    for col in numeric_cols.columns:
        series = numeric_cols[col].dropna()
        if len(series) == 0:
            continue
            
        total_cells += len(series)
        
        # IQR-based outliers
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0:
            outliers_iqr = ((series < (q1 - 1.5 * iqr)) | (series > (q3 + 1.5 * iqr))).sum()
            total_outliers_iqr += outliers_iqr
        
        # Z-score based outliers (>3 std devs)
        if series.std() > 0:
            z_scores = np.abs((series - series.mean()) / series.std())
            outliers_zscore = (z_scores > 3).sum()
            total_outliers_zscore += outliers_zscore
        
        # Percentiles
        percentiles_5.append(series.quantile(0.05))
        percentiles_95.append(series.quantile(0.95))
        
        # Coefficient of variation (std/mean) - measures relative variability
        if series.mean() != 0:
            cvs.append(abs(series.std() / series.mean()))
        
        # Uniqueness ratio
        unique_ratios.append(series.nunique() / len(series))
        
        # Entropy (information content)
        value_counts = series.value_counts(normalize=True)
        entropy = -np.sum(value_counts * np.log2(value_counts + 1e-10))
        entropies.append(entropy)
    
    # Outlier summary statistics
    features.update({
        'stat_outliers_iqr_total': int(total_outliers_iqr),
        'stat_outliers_zscore_total': int(total_outliers_zscore),
        'stat_outliers_iqr_pct': float(total_outliers_iqr / total_cells) if total_cells > 0 else 0.0,
        'stat_outliers_zscore_pct': float(total_outliers_zscore / total_cells) if total_cells > 0 else 0.0
    })
    
    # Percentile and variability metrics
    if percentiles_5:
        features.update({
            'stat_percentile_5': float(np.mean(percentiles_5)),
            'stat_percentile_95': float(np.mean(percentiles_95)),
            'stat_percentile_range': float(np.mean(percentiles_95) - np.mean(percentiles_5))
        })
    
    if cvs:
        features.update({
            'stat_cv_mean': float(np.mean(cvs)),
            'stat_cv_std': float(np.std(cvs)) if len(cvs) > 1 else 0.0
        })
    
    # Uniqueness and entropy
    if unique_ratios:
        features.update({
            'stat_unique_ratio_mean': float(np.mean(unique_ratios)),
            'stat_unique_ratio_std': float(np.std(unique_ratios)) if len(unique_ratios) > 1 else 0.0
        })
    
    if entropies:
        features.update({
            'stat_entropy_mean': float(np.mean(entropies)),
            'stat_entropy_std': float(np.std(entropies)) if len(entropies) > 1 else 0.0
        })
    
    # Special value patterns
    total_zeros = (numeric_cols == 0).sum().sum()
    total_negatives = (numeric_cols < 0).sum().sum()
    total_numeric_cells = numeric_cols.shape[0] * numeric_cols.shape[1]
    
    features.update({
        'stat_zeros_pct': float(total_zeros / total_numeric_cells) if total_numeric_cells > 0 else 0.0,
        'stat_negatives_pct': float(total_negatives / total_numeric_cells) if total_numeric_cells > 0 else 0.0
    })
    
    # === CATEGORICAL/TEXT COLUMN ANALYSIS ===
    cat_cols = df.select_dtypes(include=['object', 'category'])
    
    # Pattern conformity analysis for categorical columns
    pattern_features = _analyze_categorical_patterns(cat_cols)
    features.update(pattern_features)
    
    # === MISSING DATA PATTERNS ===
    missing_features = _analyze_missing_patterns(df)
    features.update(missing_features)
    
    # Ensure all values are JSON-serializable
    for k, v in features.items():
        if pd.isna(v) or np.isinf(v):
            features[k] = 0.0
        elif isinstance(v, (np.integer, np.int64, np.int32)):
            features[k] = int(v)
        elif isinstance(v, (np.floating, np.float64, np.float32)):
            features[k] = float(v)
    
    return features


def _analyze_categorical_patterns(cat_cols: pd.DataFrame) -> Dict[str, Any]:
    """Analyze patterns in categorical/text columns"""
    if cat_cols.shape[1] == 0:
        return {
            'stat_cat_cols': 0,
            'stat_cat_avg_length': 0.0,
            'stat_cat_length_std': 0.0,
            'stat_cat_special_chars_pct': 0.0,
            'stat_cat_numeric_strings_pct': 0.0,
            'stat_cat_pattern_diversity': 0.0
        }
    
    features = {'stat_cat_cols': int(cat_cols.shape[1])}
    
    all_lengths = []
    special_char_count = 0
    numeric_string_count = 0
    total_strings = 0
    pattern_diversity = []
    
    for col in cat_cols.columns:
        series = cat_cols[col].dropna().astype(str)
        if len(series) == 0:
            continue
        
        # String length analysis
        lengths = series.str.len()
        all_lengths.extend(lengths.tolist())
        
        # Special character analysis
        special_chars = series.str.contains(r'[^a-zA-Z0-9\s]', regex=True, na=False).sum()
        special_char_count += special_chars
        
        # Numeric string detection
        numeric_strings = series.str.match(r'^\d+\.?\d*$', na=False).sum()
        numeric_string_count += numeric_strings
        
        total_strings += len(series)
        
        # Pattern diversity (number of unique patterns)
        # Simplified: count unique first characters as a proxy for pattern diversity
        patterns = series.str[0].value_counts()
        pattern_diversity.append(len(patterns))
    
    if all_lengths:
        features.update({
            'stat_cat_avg_length': float(np.mean(all_lengths)),
            'stat_cat_length_std': float(np.std(all_lengths)) if len(all_lengths) > 1 else 0.0
        })
    
    if total_strings > 0:
        features.update({
            'stat_cat_special_chars_pct': float(special_char_count / total_strings),
            'stat_cat_numeric_strings_pct': float(numeric_string_count / total_strings)
        })
    
    if pattern_diversity:
        features['stat_cat_pattern_diversity'] = float(np.mean(pattern_diversity))
    
    return features


def _analyze_missing_patterns(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze missing data patterns beyond simple null counts"""
    features = {}
    
    # Missing data correlation - do certain columns tend to be missing together?
    missing_matrix = df.isnull()
    
    if missing_matrix.any().any():
        # Calculate missing data correlation
        missing_corr = missing_matrix.corr()
        # Average absolute correlation between missing patterns
        upper_triangle = missing_corr.where(np.triu(np.ones(missing_corr.shape), k=1).astype(bool))
        avg_missing_corr = float(upper_triangle.abs().mean().mean()) if not upper_triangle.empty else 0.0
        
        # Missing data clustering - are missing values clustered in certain rows?
        missing_per_row = missing_matrix.sum(axis=1)
        missing_row_variance = float(missing_per_row.var()) if len(missing_per_row) > 1 else 0.0
        
        # Consecutive missing patterns
        consecutive_missing = 0
        for col in df.columns:
            if df[col].isnull().any():
                # Find runs of consecutive missing values
                is_null = df[col].isnull()
                groups = (is_null != is_null.shift()).cumsum()
                runs = is_null.groupby(groups).sum()
                consecutive_missing += (runs > 1).sum()
        
        features.update({
            'stat_missing_correlation': avg_missing_corr,
            'stat_missing_row_variance': missing_row_variance,
            'stat_consecutive_missing_runs': int(consecutive_missing)
        })
    else:
        features.update({
            'stat_missing_correlation': 0.0,
            'stat_missing_row_variance': 0.0,
            'stat_consecutive_missing_runs': 0
        })
    
    return features