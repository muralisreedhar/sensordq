import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List, Callable
import warnings
warnings.filterwarnings("ignore")

def sensor_timeseries_features(
    df_current: pd.DataFrame,
    historical_files: Dict[str, pd.DataFrame],
    current_filename: str,
    *,
    date_extractor: Optional[Callable[[str], Optional[datetime]]] = None,
    lookback_days: List[int] = [7, 14, 30],
    value_cols: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Extract time-series features by comparing current file against historical data.
    
    Parameters:
    -----------
    df_current : pd.DataFrame
        Current file data
    historical_files : Dict[str, pd.DataFrame]
        Dictionary mapping filename -> DataFrame of historical files
    current_filename : str
        Name of current file
    date_extractor : callable, optional
        Function to extract date from filename. If None, uses default pattern.
    lookback_days : List[int]
        List of lookback periods in days for rolling statistics
    value_cols : List[str], optional
        Specific columns to track for value-based time series features
    """
    features = {}
    
    # Extract date from current filename
    if date_extractor is None:
        date_extractor = _default_date_extractor
    
    current_date = date_extractor(current_filename)
    if current_date is None:
        # Return zero features if we can't parse the date
        return _get_timeseries_default_features(lookback_days)
    
    # === BUILD HISTORICAL TIME SERIES ===
    historical_data = _build_historical_timeseries(
        historical_files, current_date, date_extractor, lookback_days
    )
    
    # === OPERATIONAL METRICS TIME SERIES ===
    operational_features = _extract_operational_timeseries(
        df_current, historical_data, lookback_days
    )
    features.update(operational_features)
    
    # === STATISTICAL METRICS TIME SERIES ===
    statistical_features = _extract_statistical_timeseries(
        df_current, historical_data, lookback_days
    )
    features.update(statistical_features)
    
    # === VALUE COLUMNS TIME SERIES ===
    if value_cols:
        value_features = _extract_value_timeseries(
            df_current, historical_data, lookback_days, value_cols
        )
        features.update(value_features)
    
    # === TEMPORAL PATTERNS ===
    temporal_features = _extract_temporal_patterns(current_date, historical_data)
    features.update(temporal_features)
    
    # === TREND ANALYSIS ===
    trend_features = _extract_trend_features(historical_data, lookback_days)
    features.update(trend_features)
    
    # Ensure all values are JSON-serializable
    for k, v in features.items():
        if pd.isna(v) or np.isinf(v):
            features[k] = 0.0
        elif isinstance(v, (np.integer, np.int64, np.int32)):
            features[k] = int(v)
        elif isinstance(v, (np.floating, np.float64, np.float32)):
            features[k] = float(v)
    
    return features


def _default_date_extractor(filename: str) -> Optional[datetime]:
    """Extract date from filename with pattern: prefix_mmddyyyy.ext"""
    import re
    m = re.search(r'_(\d{2})(\d{2})(\d{4})\.', filename)
    if m:
        month, day, year = m.groups()
        try:
            return datetime(int(year), int(month), int(day))
        except ValueError:
            return None
    return None


def _get_timeseries_default_features(lookback_days: List[int]) -> Dict[str, Any]:
    """Return default zero features when timeseries analysis can't be performed"""
    features = {}
    
    # Default operational features
    for days in lookback_days:
        features.update({
            f'ts_row_count_rolling_{days}d_mean': 0.0,
            f'ts_row_count_rolling_{days}d_std': 0.0,
            f'ts_col_count_rolling_{days}d_mean': 0.0,
            f'ts_filesize_rolling_{days}d_mean': 0.0,
            f'ts_filesize_rolling_{days}d_std': 0.0
        })
    
    # Default statistical features
    features.update({
        'ts_nulls_pct_7d_mean': 0.0, 'ts_nulls_pct_7d_std': 0.0,
        'ts_outliers_pct_7d_mean': 0.0, 'ts_outliers_pct_7d_std': 0.0
    })
    
    # Default temporal features
    features.update({
        'ts_day_of_week': 0, 'ts_is_month_end': 0, 'ts_is_quarter_end': 0,
        'ts_days_since_last_file': 0
    })
    
    # Default trend features
    features.update({
        'ts_row_count_trend_7d': 0.0, 'ts_row_count_trend_30d': 0.0,
        'ts_volatility_7d': 0.0, 'ts_volatility_30d': 0.0
    })
    
    return features


def _build_historical_timeseries(
    historical_files: Dict[str, pd.DataFrame],
    current_date: datetime,
    date_extractor: Callable,
    lookback_days: List[int]
) -> pd.DataFrame:
    """Build a time series DataFrame with key metrics for historical files"""
    
    max_lookback = max(lookback_days) if lookback_days else 30
    cutoff_date = current_date - timedelta(days=max_lookback + 5)  # Extra buffer
    
    records = []
    for filename, df in historical_files.items():
        file_date = date_extractor(filename)
        if file_date is None or file_date < cutoff_date or file_date >= current_date:
            continue
        
        # Extract key metrics for this historical file
        record = {
            'date': file_date,
            'filename': filename,
            'row_count': df.shape[0],
            'col_count': df.shape[1],
            'filesize_est': df.memory_usage(deep=True).sum() / 1024.0,  # KB
            'nulls_pct': df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) if df.shape[0] * df.shape[1] > 0 else 0,
        }
        
        # Add basic statistical metrics
        numeric_cols = df.select_dtypes(include=[np.number])
        if numeric_cols.shape[1] > 0:
            record.update({
                'num_mean_of_means': numeric_cols.mean().mean(),
                'num_std_of_stds': numeric_cols.std().std() if numeric_cols.shape[1] > 1 else 0,
                'outliers_pct': _calculate_outlier_percentage(numeric_cols)
            })
        else:
            record.update({
                'num_mean_of_means': 0.0,
                'num_std_of_stds': 0.0,
                'outliers_pct': 0.0
            })
        
        records.append(record)
    
    if not records:
        return pd.DataFrame()
    
    # Create time series DataFrame sorted by date
    ts_df = pd.DataFrame(records).sort_values('date').reset_index(drop=True)
    return ts_df


def _calculate_outlier_percentage(numeric_cols: pd.DataFrame) -> float:
    """Calculate percentage of outliers using IQR method across all numeric columns"""
    total_outliers = 0
    total_cells = 0
    
    for col in numeric_cols.columns:
        series = numeric_cols[col].dropna()
        if len(series) == 0:
            continue
        
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0:
            outliers = ((series < (q1 - 1.5 * iqr)) | (series > (q3 + 1.5 * iqr))).sum()
            total_outliers += outliers
        
        total_cells += len(series)
    
    return float(total_outliers / total_cells) if total_cells > 0 else 0.0


def _extract_operational_timeseries(
    df_current: pd.DataFrame,
    historical_data: pd.DataFrame,
    lookback_days: List[int]
) -> Dict[str, Any]:
    """Extract rolling statistics for operational metrics"""
    features = {}
    
    if historical_data.empty:
        return _get_timeseries_default_features(lookback_days)
    
    current_metrics = {
        'row_count': df_current.shape[0],
        'col_count': df_current.shape[1],
        'filesize_est': df_current.memory_usage(deep=True).sum() / 1024.0
    }
    
    for days in lookback_days:
        lookback_data = historical_data.tail(days) if len(historical_data) >= days else historical_data
        
        if len(lookback_data) > 0:
            # Rolling statistics for each metric
            for metric in ['row_count', 'col_count', 'filesize_est']:
                values = lookback_data[metric]
                features[f'ts_{metric}_rolling_{days}d_mean'] = float(values.mean())
                features[f'ts_{metric}_rolling_{days}d_std'] = float(values.std()) if len(values) > 1 else 0.0
                
                # Z-score of current value vs rolling mean
                if len(values) > 0 and values.std() > 0:
                    zscore = (current_metrics[metric] - values.mean()) / values.std()
                    features[f'ts_{metric}_zscore_{days}d'] = float(zscore)
                else:
                    features[f'ts_{metric}_zscore_{days}d'] = 0.0
    
    return features


def _extract_statistical_timeseries(
    df_current: pd.DataFrame,
    historical_data: pd.DataFrame,
    lookback_days: List[int]
) -> Dict[str, Any]:
    """Extract rolling statistics for data quality metrics"""
    features = {}
    
    if historical_data.empty:
        return {
            'ts_nulls_pct_7d_mean': 0.0, 'ts_nulls_pct_7d_std': 0.0,
            'ts_outliers_pct_7d_mean': 0.0, 'ts_outliers_pct_7d_std': 0.0
        }
    
    # Calculate current statistical metrics
    current_nulls_pct = df_current.isnull().sum().sum() / (df_current.shape[0] * df_current.shape[1]) if df_current.shape[0] * df_current.shape[1] > 0 else 0
    
    numeric_cols = df_current.select_dtypes(include=[np.number])
    current_outliers_pct = _calculate_outlier_percentage(numeric_cols)
    
    # Use 7-day lookback for statistical metrics (can be adjusted)
    lookback_7d = historical_data.tail(7) if len(historical_data) >= 7 else historical_data
    
    if len(lookback_7d) > 0:
        features.update({
            'ts_nulls_pct_7d_mean': float(lookback_7d['nulls_pct'].mean()),
            'ts_nulls_pct_7d_std': float(lookback_7d['nulls_pct'].std()) if len(lookback_7d) > 1 else 0.0,
            'ts_outliers_pct_7d_mean': float(lookback_7d['outliers_pct'].mean()),
            'ts_outliers_pct_7d_std': float(lookback_7d['outliers_pct'].std()) if len(lookback_7d) > 1 else 0.0
        })
        
        # Z-scores for current values
        if lookback_7d['nulls_pct'].std() > 0:
            features['ts_nulls_pct_zscore_7d'] = float((current_nulls_pct - lookback_7d['nulls_pct'].mean()) / lookback_7d['nulls_pct'].std())
        else:
            features['ts_nulls_pct_zscore_7d'] = 0.0
            
        if lookback_7d['outliers_pct'].std() > 0:
            features['ts_outliers_pct_zscore_7d'] = float((current_outliers_pct - lookback_7d['outliers_pct'].mean()) / lookback_7d['outliers_pct'].std())
        else:
            features['ts_outliers_pct_zscore_7d'] = 0.0
    
    return features


def _extract_value_timeseries(
    df_current: pd.DataFrame,
    historical_data: pd.DataFrame,
    lookback_days: List[int],
    value_cols: List[str]
) -> Dict[str, Any]:
    """Extract time series features for specific value columns"""
    features = {}
    
    # This would require historical value column data to be pre-computed
    # For now, we'll create placeholder structure that can be extended
    for col in value_cols[:3]:  # Limit to first 3 columns for efficiency
        if col in df_current.columns:
            current_sum = float(df_current[col].fillna(0).sum())
            
            # These would be computed from historical data if available
            # For now, setting defaults
            for days in [7, 30]:  # Focus on key lookback periods
                features.update({
                    f'ts_{col}_sum_rolling_{days}d_mean': 0.0,
                    f'ts_{col}_sum_rolling_{days}d_std': 0.0,
                    f'ts_{col}_sum_zscore_{days}d': 0.0
                })
    
    return features


def _extract_temporal_patterns(current_date: datetime, historical_data: pd.DataFrame) -> Dict[str, Any]:
    """Extract temporal pattern features"""
    features = {}
    
    # Day of week (0=Monday, 6=Sunday)
    features['ts_day_of_week'] = int(current_date.weekday())
    
    # Month-end detection (last 3 days of month)
    last_day_of_month = (current_date.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
    days_to_month_end = (last_day_of_month - current_date).days
    features['ts_is_month_end'] = int(days_to_month_end <= 2)
    
    # Quarter-end detection
    quarter_ends = [3, 6, 9, 12]
    is_quarter_end_month = current_date.month in quarter_ends
    features['ts_is_quarter_end'] = int(is_quarter_end_month and days_to_month_end <= 2)
    
    # Days since last file
    if not historical_data.empty:
        last_file_date = historical_data['date'].iloc[-1]
        features['ts_days_since_last_file'] = int((current_date - last_file_date).days)
    else:
        features['ts_days_since_last_file'] = 0
    
    # Seasonal indicators
    features['ts_month'] = int(current_date.month)
    features['ts_is_weekend'] = int(current_date.weekday() >= 5)
    
    return features


def _extract_trend_features(historical_data: pd.DataFrame, lookback_days: List[int]) -> Dict[str, Any]:
    """Extract trend and volatility features"""
    features = {}
    
    if historical_data.empty or len(historical_data) < 3:
        return {
            'ts_row_count_trend_7d': 0.0, 'ts_row_count_trend_30d': 0.0,
            'ts_volatility_7d': 0.0, 'ts_volatility_30d': 0.0,
            'ts_stability_score_7d': 0.0, 'ts_stability_score_30d': 0.0
        }
    
    # Calculate trends using simple linear regression slope
    for days in [7, 30]:
        if days in lookback_days or days <= 30:
            data_subset = historical_data.tail(days) if len(historical_data) >= days else historical_data
            
            if len(data_subset) >= 3:
                # Row count trend
                x = np.arange(len(data_subset))
                y = data_subset['row_count'].values
                
                if len(x) > 1 and np.var(x) > 0:
                    slope = np.cov(x, y)[0, 1] / np.var(x)
                    features[f'ts_row_count_trend_{days}d'] = float(slope)
                else:
                    features[f'ts_row_count_trend_{days}d'] = 0.0
                
                # Volatility (coefficient of variation)
                if y.mean() != 0:
                    volatility = y.std() / abs(y.mean())
                    features[f'ts_volatility_{days}d'] = float(volatility)
                else:
                    features[f'ts_volatility_{days}d'] = 0.0
                
                # Stability score (inverse of relative standard deviation)
                rel_std = y.std() / (y.mean() + 1)  # +1 to avoid division by zero
                stability = 1 / (1 + rel_std)  # Score between 0 and 1
                features[f'ts_stability_score_{days}d'] = float(stability)
            else:
                features.update({
                    f'ts_row_count_trend_{days}d': 0.0,
                    f'ts_volatility_{days}d': 0.0,
                    f'ts_stability_score_{days}d': 0.0
                })
    
    return features