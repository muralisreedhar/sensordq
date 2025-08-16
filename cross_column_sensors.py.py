import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, Optional
import warnings
warnings.filterwarnings("ignore")

def sensor_cross_column_relationships(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Capture multivariate patterns and relationships between columns.
    Detects schema changes, correlation shifts, and structural anomalies.
    """
    features = {}
    
    # === CORRELATION ANALYSIS ===
    correlation_features = _analyze_correlations(df)
    features.update(correlation_features)
    
    # === PRINCIPAL COMPONENT ANALYSIS ===
    pca_features = _analyze_pca_patterns(df)
    features.update(pca_features)
    
    # === SCHEMA STABILITY ===
    schema_features = _analyze_schema_stability(df)
    features.update(schema_features)
    
    # === COLUMN INTERACTION EFFECTS ===
    interaction_features = _analyze_column_interactions(df)
    features.update(interaction_features)
    
    # Ensure all values are JSON-serializable and handle NaN/inf
    for k, v in features.items():
        if pd.isna(v) or np.isinf(v):
            features[k] = 0.0
        elif isinstance(v, (np.integer, np.int64, np.int32)):
            features[k] = int(v)
        elif isinstance(v, (np.floating, np.float64, np.float32)):
            features[k] = float(v)
    
    return features


def _analyze_correlations(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze correlation patterns between numeric columns"""
    features = {}
    
    numeric_cols = df.select_dtypes(include=[np.number])
    
    if numeric_cols.shape[1] < 2:
        return {
            'corr_pearson_mean': 0.0, 'corr_pearson_std': 0.0, 'corr_pearson_max': 0.0,
            'corr_spearman_mean': 0.0, 'corr_spearman_std': 0.0, 'corr_spearman_max': 0.0,
            'corr_high_correlations_count': 0, 'corr_negative_correlations_count': 0,
            'corr_perfect_correlations_count': 0
        }
    
    try:
        # Pearson correlations
        pearson_corr = numeric_cols.corr(method='pearson')
        # Extract upper triangle (excluding diagonal)
        mask = np.triu(np.ones_like(pearson_corr, dtype=bool), k=1)
        pearson_values = pearson_corr.where(mask).stack().dropna()
        
        if len(pearson_values) > 0:
            features.update({
                'corr_pearson_mean': float(pearson_values.abs().mean()),
                'corr_pearson_std': float(pearson_values.std()),
                'corr_pearson_max': float(pearson_values.abs().max()),
                'corr_high_correlations_count': int((pearson_values.abs() > 0.8).sum()),
                'corr_negative_correlations_count': int((pearson_values < -0.3).sum()),
                'corr_perfect_correlations_count': int((pearson_values.abs() > 0.99).sum())
            })
        
        # Spearman correlations (rank-based, captures non-linear relationships)
        spearman_corr = numeric_cols.corr(method='spearman')
        spearman_values = spearman_corr.where(mask).stack().dropna()
        
        if len(spearman_values) > 0:
            features.update({
                'corr_spearman_mean': float(spearman_values.abs().mean()),
                'corr_spearman_std': float(spearman_values.std()),
                'corr_spearman_max': float(spearman_values.abs().max())
            })
        
    except Exception:
        # Fallback if correlation computation fails
        features.update({
            'corr_pearson_mean': 0.0, 'corr_pearson_std': 0.0, 'corr_pearson_max': 0.0,
            'corr_spearman_mean': 0.0, 'corr_spearman_std': 0.0, 'corr_spearman_max': 0.0,
            'corr_high_correlations_count': 0, 'corr_negative_correlations_count': 0,
            'corr_perfect_correlations_count': 0
        })
    
    return features


def _analyze_pca_patterns(df: pd.DataFrame) -> Dict[str, Any]:
    """Extract principal component features to capture major data patterns"""
    features = {}
    
    numeric_cols = df.select_dtypes(include=[np.number]).fillna(0)
    
    if numeric_cols.shape[1] < 2 or numeric_cols.shape[0] < 2:
        return {
            'pca_explained_variance_1': 0.0, 'pca_explained_variance_2': 0.0,
            'pca_explained_variance_ratio_1': 0.0, 'pca_explained_variance_ratio_2': 0.0,
            'pca_cumulative_variance_2': 0.0, 'pca_n_components_90pct': 0
        }
    
    try:
        # Standardize features for PCA
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(numeric_cols)
        
        # Fit PCA
        n_components = min(numeric_cols.shape[1], numeric_cols.shape[0], 10)  # Limit for efficiency
        pca = PCA(n_components=n_components)
        pca.fit(scaled_data)
        
        explained_variance = pca.explained_variance_
        explained_variance_ratio = pca.explained_variance_ratio_
        
        features.update({
            'pca_explained_variance_1': float(explained_variance[0]) if len(explained_variance) > 0 else 0.0,
            'pca_explained_variance_2': float(explained_variance[1]) if len(explained_variance) > 1 else 0.0,
            'pca_explained_variance_ratio_1': float(explained_variance_ratio[0]) if len(explained_variance_ratio) > 0 else 0.0,
            'pca_explained_variance_ratio_2': float(explained_variance_ratio[1]) if len(explained_variance_ratio) > 1 else 0.0,
            'pca_cumulative_variance_2': float(explained_variance_ratio[:2].sum()) if len(explained_variance_ratio) > 1 else float(explained_variance_ratio[0]) if len(explained_variance_ratio) > 0 else 0.0
        })
        
        # Number of components needed to explain 90% of variance
        cumsum_variance = np.cumsum(explained_variance_ratio)
        n_comp_90 = int(np.argmax(cumsum_variance >= 0.9) + 1) if (cumsum_variance >= 0.9).any() else len(cumsum_variance)
        features['pca_n_components_90pct'] = n_comp_90
        
    except Exception:
        # Fallback if PCA fails
        features.update({
            'pca_explained_variance_1': 0.0, 'pca_explained_variance_2': 0.0,
            'pca_explained_variance_ratio_1': 0.0, 'pca_explained_variance_ratio_2': 0.0,
            'pca_cumulative_variance_2': 0.0, 'pca_n_components_90pct': 0
        })
    
    return features


def _analyze_schema_stability(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze schema-related patterns that might indicate structural changes"""
    features = {}
    
    # Column name patterns
    col_names = list(df.columns)
    
    # Naming convention analysis
    numeric_suffix_count = sum(1 for col in col_names if str(col).split('_')[-1].isdigit())
    underscore_count = sum(col.count('_') for col in col_names if isinstance(col, str))
    uppercase_count = sum(1 for col in col_names if isinstance(col, str) and col.isupper())
    lowercase_count = sum(1 for col in col_names if isinstance(col, str) and col.islower())
    
    features.update({
        'schema_numeric_suffix_cols': int(numeric_suffix_count),
        'schema_avg_underscores_per_col': float(underscore_count / len(col_names)) if col_names else 0.0,
        'schema_uppercase_cols': int(uppercase_count),
        'schema_lowercase_cols': int(lowercase_count)
    })
    
    # Data type consistency
    type_counts = df.dtypes.value_counts()
    features.update({
        'schema_dtype_diversity': int(len(type_counts)),
        'schema_dominant_dtype_pct': float(type_counts.iloc[0] / len(df.columns)) if len(type_counts) > 0 else 0.0
    })
    
    # Column name length patterns
    if col_names:
        name_lengths = [len(str(col)) for col in col_names]
        features.update({
            'schema_avg_col_name_length': float(np.mean(name_lengths)),
            'schema_col_name_length_std': float(np.std(name_lengths)) if len(name_lengths) > 1 else 0.0
        })
    
    return features


def _analyze_column_interactions(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze interaction effects and dependencies between columns"""
    features = {}
    
    numeric_cols = df.select_dtypes(include=[np.number])
    cat_cols = df.select_dtypes(include=['object', 'category'])
    
    # Numeric-categorical interactions
    if numeric_cols.shape[1] > 0 and cat_cols.shape[1] > 0:
        # Calculate variance in numeric columns grouped by categorical columns
        interaction_variances = []
        
        for cat_col in cat_cols.columns[:3]:  # Limit to first 3 categorical columns for efficiency
            for num_col in numeric_cols.columns[:5]:  # Limit to first 5 numeric columns
                try:
                    grouped = df.groupby(cat_col)[num_col].var()
                    if not grouped.empty and not grouped.isna().all():
                        interaction_variances.append(grouped.mean())
                except Exception:
                    continue
        
        if interaction_variances:
            features.update({
                'interact_num_cat_variance_mean': float(np.mean(interaction_variances)),
                'interact_num_cat_variance_std': float(np.std(interaction_variances)) if len(interaction_variances) > 1 else 0.0
            })
        else:
            features.update({
                'interact_num_cat_variance_mean': 0.0,
                'interact_num_cat_variance_std': 0.0
            })
    else:
        features.update({
            'interact_num_cat_variance_mean': 0.0,
            'interact_num_cat_variance_std': 0.0
        })
    
    # Ratio and difference features for key numeric pairs
    if numeric_cols.shape[1] >= 2:
        # Take first few numeric columns and create ratio/difference features
        cols = numeric_cols.columns[:4]  # Limit for efficiency
        ratios = []
        differences = []
        
        for i, col1 in enumerate(cols):
            for col2 in cols[i+1:]:
                try:
                    series1 = numeric_cols[col1].fillna(0)
                    series2 = numeric_cols[col2].fillna(0)
                    
                    # Avoid division by zero
                    mask = series2 != 0
                    if mask.any():
                        ratio = (series1[mask] / series2[mask]).replace([np.inf, -np.inf], 0)
                        ratios.extend(ratio.tolist())
                    
                    diff = (series1 - series2).abs()
                    differences.extend(diff.tolist())
                    
                except Exception:
                    continue
        
        if ratios:
            features.update({
                'interact_ratio_mean': float(np.mean(ratios)),
                'interact_ratio_std': float(np.std(ratios)) if len(ratios) > 1 else 0.0
            })
        
        if differences:
            features.update({
                'interact_diff_mean': float(np.mean(differences)),
                'interact_diff_std': float(np.std(differences)) if len(differences) > 1 else 0.0
            })
    
    # Default values if no interactions computed
    features.setdefault('interact_ratio_mean', 0.0)
    features.setdefault('interact_ratio_std', 0.0)
    features.setdefault('interact_diff_mean', 0.0)
    features.setdefault('interact_diff_std', 0.0)
    
    return features