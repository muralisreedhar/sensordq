import os
import sys
import json
import hashlib
from typing import Dict, Any, Optional, List, Tuple, Callable, Union
from pathlib import Path
import warnings
from datetime import datetime
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# Import the enhanced sensor modules
# These would be imported from separate files in practice:
from advanced_statistical_sensors import sensor_advanced_statistical
from cross_column_sensors import sensor_cross_column_relationships  
from timeseries_sensors import sensor_timeseries_features
from drift_detection_sensors import sensor_data_drift_detection, compute_historical_baseline_stats

def build_enhanced_feature_vector(
    df_current: pd.DataFrame,
    df_ref: Optional[pd.DataFrame] = None,
    historical_files: Optional[Dict[str, pd.DataFrame]] = None,
    current_filename: str = "",
    *,
    # Enhanced sensor options
    include_advanced_stats: bool = True,
    include_cross_column: bool = True,
    include_timeseries: bool = True,
    include_drift_detection: bool = True,
    
    # Original sensor options (from your existing code)
    id_col: Optional[str] = None,
    value_cols: Optional[List[str]] = None,
    per_field: bool = True,
    filepath: Optional[str] = None,
    
    # Time series specific options
    lookback_days: List[int] = [7, 14, 30],
    date_extractor: Optional[Callable[[str], Optional[datetime]]] = None,
    
    # Drift detection options
    historical_baseline_stats: Optional[Dict] = None,
    drift_threshold: float = 0.1
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Enhanced feature vector builder that combines original sensors with new advanced sensors.
    
    Parameters:
    -----------
    df_current : pd.DataFrame
        Current file data
    df_ref : pd.DataFrame, optional
        Reference file (e.g., yesterday's file)
    historical_files : Dict[str, pd.DataFrame], optional
        Historical files for time-series analysis
    current_filename : str
        Name of current file (needed for time-series features)
    
    Enhanced sensor flags:
    include_advanced_stats : bool
        Include advanced statistical sensors (distribution analysis, outliers, etc.)
    include_cross_column : bool
        Include cross-column relationship sensors (correlations, PCA, etc.)
    include_timeseries : bool
        Include time-series features (requires historical_files)
    include_drift_detection : bool
        Include drift detection sensors
        
    Original parameters maintained for compatibility...
    """
    
    features = {}
    
    # === ORIGINAL SENSORS (from your existing framework) ===
    
    # Operational sensors
    features.update(sensor_operational_enhanced(df_current, filepath))
    
    # Structural sensors  
    features.update(sensor_structural_enhanced(df_current))
    
    # Basic content sensors (enhanced versions)
    features.update(sensor_numeric_content_enhanced(df_current))
    features.update(sensor_categorical_content_enhanced(df_current))
    
    # Original relational sensors (enhanced)
    if df_ref is not None or id_col or value_cols:
        features.update(sensor_relational_enhanced(
            df_current, df_ref, id_col, value_cols, per_field, prefix="rel_"
        ))
    
    # === ENHANCED SENSORS ===
    
    # Advanced statistical analysis
    if include_advanced_stats:
        try:
            advanced_stats = sensor_advanced_statistical(df_current)
            features.update(advanced_stats)
        except Exception as e:
            print(f"Warning: Advanced statistical sensors failed: {e}")
    
    # Cross-column relationships
    if include_cross_column:
        try:
            cross_column_features = sensor_cross_column_relationships(df_current)
            features.update(cross_column_features)
        except Exception as e:
            print(f"Warning: Cross-column sensors failed: {e}")
    
    # Time-series features
    if include_timeseries and historical_files and current_filename:
        try:
            timeseries_features = sensor_timeseries_features(
                df_current=df_current,
                historical_files=historical_files,
                current_filename=current_filename,
                date_extractor=date_extractor,
                lookback_days=lookback_days,
                value_cols=value_cols
            )
            features.update(timeseries_features)
        except Exception as e:
            print(f"Warning: Time-series sensors failed: {e}")
    
    # Data drift detection
    if include_drift_detection:
        try:
            drift_features = sensor_data_drift_detection(
                df_current=df_current,
                df_reference=df_ref,
                historical_stats=historical_baseline_stats,
                drift_threshold=drift_threshold
            )
            features.update(drift_features)
        except Exception as e:
            print(f"Warning: Drift detection sensors failed: {e}")
    
    # === FINALIZATION ===
    
    # Ensure all values are JSON-serializable and handle NaN/inf
    for k, v in list(features.items()):
        if pd.isna(v) or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
            features[k] = 0.0
        elif isinstance(v, (np.integer, np.int64, np.int32)):
            features[k] = int(v)
        elif isinstance(v, (np.floating, np.float64, np.float32)):
            features[k] = float(v)
    
    # Create ordered feature names list (excluding metadata)
    feature_names = sorted([k for k in features.keys() if not k.endswith("_hash")])
    if 'op_col_hash_int' in features and 'op_col_hash_int' not in feature_names:
        feature_names.append('op_col_hash_int')
    feature_names = sorted(feature_names)
    
    return features, feature_names


def enhanced_assemble_dataset(
    files: Dict[str, pd.DataFrame],
    ref_lookup: Optional[Dict[str, str]] = None,
    *,
    # Domain handling (from original)
    domain_resolver: Optional[Union[Callable[[str], str], str]] = None,
    id_col: Optional[str] = None,
    value_cols_map: Optional[Union[List[str], Dict[str, List[str]]]] = None,
    per_field: bool = True,
    filepaths: Optional[Dict[str, str]] = None,
    
    # Enhanced sensor options
    sensor_config: Optional[Dict[str, bool]] = None,
    lookback_days: List[int] = [7, 14, 30],
    compute_baseline_stats: bool = False,
    drift_threshold: float = 0.1
) -> Tuple[pd.DataFrame, List[str], Dict]:
    """
    Enhanced dataset assembly with configurable advanced sensors.
    
    Returns:
    --------
    X : pd.DataFrame
        Feature matrix with domain_id column
    feature_names : List[str] 
        List of feature column names
    metadata : Dict
        Additional metadata including baseline stats if computed
    """
    
    # Default sensor configuration
    if sensor_config is None:
        sensor_config = {
            'include_advanced_stats': True,
            'include_cross_column': True,
            'include_timeseries': True,
            'include_drift_detection': True
        }
    
    # Compute historical baseline stats if requested
    baseline_stats = None
    if compute_baseline_stats and sensor_config.get('include_drift_detection', False):
        baseline_stats = compute_historical_baseline_stats(files, lookback_days=max(lookback_days))
    
    # Domain resolver setup (from original code)
    def _default_domain_from_filename(fname: str) -> str:
        import re
        m = re.search(r'^(.*)_\d{2}\d{2}\d{4}\.[^.]+$', fname)
        return m.group(1) if m else re.sub(r'\.[^.]+$', '', fname)

    if domain_resolver is None:
        _resolve = _default_domain_from_filename
    elif isinstance(domain_resolver, str):
        import re
        pattern = re.compile(domain_resolver)
        def _resolve(fname: str) -> str:
            m = pattern.search(fname)
            return m.group(1) if (m and m.groups()) else _default_domain_from_filename(fname)
    else:
        _resolve = domain_resolver

    # Build rows with enhanced features
    rows = []
    all_feature_keys = set()
    
    for fname, df in files.items():
        # Get reference file
        ref_df = files.get(ref_lookup.get(fname)) if ref_lookup else None
        
        # Derive domain
        domain_id = _resolve(fname)
        
        # Get value columns for this domain
        if isinstance(value_cols_map, dict):
            vc = value_cols_map.get(domain_id, [])
        else:
            vc = value_cols_map or []
        
        # Build enhanced feature vector
        features, _ = build_enhanced_feature_vector(
            df_current=df,
            df_ref=ref_df,
            historical_files=files,  # Pass all files for time-series analysis
            current_filename=fname,
            id_col=id_col,
            value_cols=vc,
            per_field=per_field,
            filepath=(filepaths or {}).get(fname),
            lookback_days=lookback_days,
            historical_baseline_stats=baseline_stats,
            drift_threshold=drift_threshold,
            **sensor_config
        )
        
        # Build row
        row = {"filename": fname, "domain_id": domain_id}
        row.update(features)
        rows.append(row)
        all_feature_keys.update(features.keys())
    
    if not rows:
        return pd.DataFrame(), [], {}
    
    # Create DataFrame with consistent schema
    ordered_features = sorted(all_feature_keys)
    cols = ["filename", "domain_id"] + ordered_features
    X = pd.DataFrame(rows)[cols].set_index("filename")
    X[ordered_features] = X[ordered_features].fillna(0)
    
    metadata = {
        'sensor_config': sensor_config,
        'baseline_stats': baseline_stats,
        'lookback_days': lookback_days,
        'total_features': len(ordered_features)
    }
    
    return X, ordered_features, metadata


# === ENHANCED VERSIONS OF ORIGINAL SENSORS ===
# These are improved versions of your original sensors with better error handling
# and additional features

def sensor_operational_enhanced(df: pd.DataFrame, filepath: Optional[str] = None) -> Dict[str, Any]:
    """Enhanced operational sensor with additional metrics"""
    features = {}
    
    # Basic shape metrics
    features['op_row_count'] = int(df.shape[0])
    features['op_col_count'] = int(df.shape[1])
    
    # File size metrics
    if filepath and Path(filepath).exists():
        features['op_filesize_kb'] = float(Path(filepath).stat().st_size) / 1024.0
    else:
        features['op_filesize_kb'] = float(df.memory_usage(deep=True).sum() / 1024.0)
    
    # Additional size metrics
    features['op_filesize_mb'] = features['op_filesize_kb'] / 1024.0
    features['op_avg_row_size_bytes'] = features['op_filesize_kb'] * 1024 / max(1, df.shape[0])
    features['op_density'] = float(df.shape[0] * df.shape[1])  # Total cells
    
    # Schema fingerprint
    col_names_str = "".join(sorted(map(str, df.columns)))
    features['op_col_hash_int'] = int(hashlib.md5(col_names_str.encode()).hexdigest()[:8], 16) % (10**8)
    
    # Schema complexity metrics
    features['op_avg_col_name_length'] = float(np.mean([len(str(col)) for col in df.columns])) if df.columns.size > 0 else 0.0
    features['op_numeric_cols_pct'] = float(len(df.select_dtypes(include=[np.number]).columns) / max(1, len(df.columns)))
    
    return features


def sensor_structural_enhanced(df: pd.DataFrame) -> Dict[str, Any]:
    """Enhanced structural sensor with additional completeness metrics"""
    features = {}
    
    # Basic null analysis
    null_counts = df.isnull().sum()
    total_cells = df.shape[0] * max(1, df.shape[1])
    total_nulls = int(null_counts.sum())
    
    features.update({
        'struct_total_nulls': total_nulls,
        'struct_pct_nulls': float(total_nulls / total_cells) if total_cells > 0 else 0.0,
        'struct_cols_with_nulls': int((null_counts > 0).sum()),
        'struct_completely_null_cols': int((null_counts == df.shape[0]).sum()),
        'struct_num_cols': int(df.shape[1])
    })
    
    # Row completeness analysis
    if df.shape[0] > 0:
        rows_with_nulls = df.isnull().any(axis=1).sum()
        completely_null_rows = df.isnull().all(axis=1).sum()
        
        features.update({
            'struct_rows_with_nulls': int(rows_with_nulls),
            'struct_rows_with_nulls_pct': float(rows_with_nulls / df.shape[0]),
            'struct_completely_null_rows': int(completely_null_rows)
        })
    
    # Data types analysis
    dtype_counts = df.dtypes.astype(str).value_counts().to_dict()
    for k, v in dtype_counts.items():
        key = f"struct_dtype_{k.replace(' ', '_').replace(':', '').replace('<', '').replace('>', '')}"
        features[key] = int(v)
    
    return features


def sensor_numeric_content_enhanced(df: pd.DataFrame) -> Dict[str, Any]:
    """Enhanced numeric content sensor with additional statistical measures"""
    numeric = df.select_dtypes(include=[np.number])
    
    if numeric.shape[1] == 0:
        return {
            'num_count_cols': 0,
            'num_mean_of_means': 0.0, 'num_std_of_means': 0.0,
            'num_mean_of_stds': 0.0, 'num_max_of_maxes': 0.0,
            'num_total_zeros': 0, 'num_total_negatives': 0,
            'num_avg_precision': 0.0, 'num_range_span_avg': 0.0
        }
    
    # Basic statistics from original sensor
    stats = numeric.describe().T
    
    features = {
        'num_count_cols': int(numeric.shape[1]),
        'num_mean_of_means': float(stats['mean'].mean()),
        'num_std_of_means': float(stats['mean'].std()) if numeric.shape[1] > 1 else 0.0,
        'num_mean_of_stds': float(stats['std'].mean()),
        'num_max_of_maxes': float(stats['max'].max()),
        'num_total_zeros': int((numeric == 0).sum().sum()),
        'num_total_negatives': int((numeric < 0).sum().sum())
    }
    
    # Enhanced metrics
    ranges = stats['max'] - stats['min']
    features['num_range_span_avg'] = float(ranges.mean())
    
    # Precision analysis (decimal places)
    precisions = []
    for col in numeric.columns:
        series = numeric[col].dropna()
        if len(series) > 0:
            # Count decimal places for float values
            decimal_counts = []
            for val in series.head(100):  # Sample for efficiency
                if isinstance(val, float) and not np.isnan(val):
                    decimal_str = f"{val:.10f}".rstrip('0')
                    if '.' in decimal_str:
                        decimal_counts.append(len(decimal_str.split('.')[1]))
                    else:
                        decimal_counts.append(0)
            if decimal_counts:
                precisions.append(np.mean(decimal_counts))
    
    features['num_avg_precision'] = float(np.mean(precisions)) if precisions else 0.0
    
    return features


def sensor_categorical_content_enhanced(df: pd.DataFrame) -> Dict[str, Any]:
    """Enhanced categorical content sensor with pattern analysis"""
    cat = df.select_dtypes(include=['object', 'category'])
    
    if cat.shape[1] == 0:
        return {
            'cat_count_cols': 0,
            'cat_mean_cardinality': 0.0, 'cat_max_cardinality': 0.0,
            'cat_std_cardinality': 0.0, 'cat_avg_string_length': 0.0,
            'cat_pattern_consistency': 0.0
        }
    
    # Basic cardinality from original sensor
    cardinality = cat.nunique(dropna=False)
    
    features = {
        'cat_count_cols': int(cat.shape[1]),
        'cat_mean_cardinality': float(cardinality.mean()),
        'cat_max_cardinality': float(cardinality.max()),
        'cat_std_cardinality': float(cardinality.std()) if len(cardinality) > 1 else 0.0
    }
    
    # Enhanced string analysis
    all_lengths = []
    pattern_scores = []
    
    for col in cat.columns:
        series = cat[col].dropna().astype(str)
        if len(series) > 0:
            lengths = series.str.len()
            all_lengths.extend(lengths.tolist())
            
            # Pattern consistency (coefficient of variation of string lengths)
            if lengths.std() > 0 and lengths.mean() > 0:
                cv = lengths.std() / lengths.mean()
                pattern_scores.append(1 / (1 + cv))  # Higher score = more consistent
    
    if all_lengths:
        features['cat_avg_string_length'] = float(np.mean(all_lengths))
    
    if pattern_scores:
        features['cat_pattern_consistency'] = float(np.mean(pattern_scores))
    
    return features


def sensor_relational_enhanced(
    df_current: pd.DataFrame,
    df_ref: Optional[pd.DataFrame] = None,
    id_col: Optional[str] = None,
    value_cols: Optional[List[str]] = None,
    per_field: bool = True,
    prefix: str = "rel_"
) -> Dict[str, Any]:
    """Enhanced relational sensor with additional comparison metrics"""
    
    # Start with original relational sensor logic
    from sensor_dq import sensor_relational  # This would import your original function
    
    # Get basic relational features
    features = sensor_relational(df_current, df_ref, id_col, value_cols, per_field, prefix)
    
    # Add enhanced relational features
    if df_ref is not None:
        # Schema comparison
        curr_cols = set(df_current.columns)
        ref_cols = set(df_ref.columns)
        
        features.update({
            f'{prefix}schema_similarity': float(len(curr_cols.intersection(ref_cols)) / len(curr_cols.union(ref_cols))) if curr_cols.union(ref_cols) else 1.0,
            f'{prefix}col_order_changed': int(list(df_current.columns) != list(df_ref.columns) if set(df_current.columns) == set(df_ref.columns) else 0)
        })
        
        # Size comparison ratios
        if df_ref.shape[0] > 0:
            features[f'{prefix}row_ratio'] = float(df_current.shape[0] / df_ref.shape[0])
        if df_ref.shape[1] > 0:
            features[f'{prefix}col_ratio'] = float(df_current.shape[1] / df_ref.shape[1])
    
    return features