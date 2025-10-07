"""
src/utils/validators.py
Input validation utilities.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Any

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Container for validation results."""
    is_valid: bool
    errors: List[str]
    warnings: List[str]
    details: Dict[str, Any]


class DataFrameValidator:
    """Validates pandas DataFrames."""

    @staticmethod
    def validate_required_columns(
            df: pd.DataFrame,
            required_columns: List[str]
    ) -> ValidationResult:
        """
        Validate that required columns exist in DataFrame.

        Args:
            df: DataFrame to validate
            required_columns: List of required column names

        Returns:
            ValidationResult
        """
        errors = []
        warnings = []

        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            errors.append(f"Missing required columns: {missing_columns}")

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            details={'missing_columns': list(missing_columns)}
        )

    @staticmethod
    def validate_data_types(
            df: pd.DataFrame,
            expected_types: Dict[str, type]
    ) -> ValidationResult:
        """
        Validate column data types.

        Args:
            df: DataFrame to validate
            expected_types: Dictionary of column names to expected types

        Returns:
            ValidationResult
        """
        errors = []
        warnings = []
        type_mismatches = {}

        for col, expected_type in expected_types.items():
            if col in df.columns:
                actual_type = df[col].dtype

                # Check type compatibility
                if expected_type == float and actual_type not in ['float64', 'float32']:
                    type_mismatches[col] = f"Expected {expected_type}, got {actual_type}"
                elif expected_type == int and actual_type not in ['int64', 'int32']:
                    type_mismatches[col] = f"Expected {expected_type}, got {actual_type}"
                elif expected_type == str and actual_type != 'object':
                    type_mismatches[col] = f"Expected {expected_type}, got {actual_type}"

        if type_mismatches:
            warnings.append(f"Type mismatches found: {type_mismatches}")

        return ValidationResult(
            is_valid=True,  # Type mismatches are warnings, not errors
            errors=errors,
            warnings=warnings,
            details={'type_mismatches': type_mismatches}
        )

    @staticmethod
    def validate_null_values(
            df: pd.DataFrame,
            max_null_fraction: float = 0.95
    ) -> ValidationResult:
        """
        Validate null value proportions.

        Args:
            df: DataFrame to validate
            max_null_fraction: Maximum allowed fraction of null values

        Returns:
            ValidationResult
        """
        errors = []
        warnings = []
        high_null_columns = {}

        for col in df.columns:
            null_fraction = df[col].isnull().mean()
            if null_fraction > max_null_fraction:
                high_null_columns[col] = f"{null_fraction:.2%}"

        if high_null_columns:
            warnings.append(f"High null columns: {high_null_columns}")

        return ValidationResult(
            is_valid=True,
            errors=errors,
            warnings=warnings,
            details={'high_null_columns': high_null_columns}
        )

    @staticmethod
    def validate_value_ranges(
            df: pd.DataFrame,
            ranges: Dict[str, tuple]
    ) -> ValidationResult:
        """
        Validate that numeric values fall within expected ranges.

        Args:
            df: DataFrame to validate
            ranges: Dictionary of column names to (min, max) tuples

        Returns:
            ValidationResult
        """
        errors = []
        warnings = []
        out_of_range = {}

        for col, (min_val, max_val) in ranges.items():
            if col in df.columns:
                # Check for values outside range
                below_min = (df[col] < min_val).sum()
                above_max = (df[col] > max_val).sum()

                if below_min > 0 or above_max > 0:
                    out_of_range[col] = {
                        'below_min': int(below_min),
                        'above_max': int(above_max)
                    }

        if out_of_range:
            warnings.append(f"Values out of range: {out_of_range}")

        return ValidationResult(
            is_valid=True,
            errors=errors,
            warnings=warnings,
            details={'out_of_range': out_of_range}
        )


class DataValidator:
    """Validates data at various stages of the pipeline."""

    def __init__(self, settings):
        """Initialize data validator."""
        self.settings = settings
        self.df_validator = DataFrameValidator()

    def validate_input_data(
            self,
            data_dict: Dict[str, pd.DataFrame]
    ) -> ValidationResult:
        """
        Validate input data completeness and quality.

        Args:
            data_dict: Dictionary of input dataframes

        Returns:
            ValidationResult
        """
        errors = []
        warnings = []
        details = {}

        # Check that required datasets exist
        required_datasets = ['alerts', 'acc_prty', 'loans', 'risk']
        missing_datasets = set(required_datasets) - set(data_dict.keys())

        if missing_datasets:
            errors.append(f"Missing required datasets: {missing_datasets}")

        # Check that datasets are not empty
        empty_datasets = [
            name for name, df in data_dict.items()
            if df.empty
        ]

        if empty_datasets:
            warnings.append(f"Empty datasets: {empty_datasets}")

        # Validate each dataset
        for name, df in data_dict.items():
            if not df.empty:
                # Check for excessive nulls
                null_result = self.df_validator.validate_null_values(
                    df,
                    self.settings.processing.missing_threshold
                )
                if null_result.warnings:
                    warnings.extend(null_result.warnings)

                details[f"{name}_shape"] = df.shape
                details[f"{name}_memory"] = f"{df.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB"

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            details=details
        )

    def validate_features(
            self,
            features_df: pd.DataFrame
    ) -> ValidationResult:
        """
        Validate generated features.

        Args:
            features_df: Generated features dataframe

        Returns:
            ValidationResult
        """
        errors = []
        warnings = []
        details = {}

        # Check for required metadata columns
        required_cols = ['party_key', 'alert_id']
        missing = set(required_cols) - set(features_df.columns)

        if missing:
            errors.append(f"Missing required metadata columns: {missing}")

        # Check for duplicate records
        duplicates = features_df.duplicated(subset=['party_key', 'alert_id']).sum()
        if duplicates > 0:
            warnings.append(f"Found {duplicates} duplicate records")
            details['duplicates'] = duplicates

        # Check for infinite values
        numeric_cols = features_df.select_dtypes(include=[np.number]).columns
        inf_counts = {}

        for col in numeric_cols:
            inf_count = np.isinf(features_df[col]).sum()
            if inf_count > 0:
                inf_counts[col] = int(inf_count)

        if inf_counts:
            warnings.append(f"Infinite values found: {inf_counts}")
            details['infinite_values'] = inf_counts

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            details=details
        )

    def validate_predictions(
            self,
            predictions_df: pd.DataFrame
    ) -> ValidationResult:
        """
        Validate model predictions.

        Args:
            predictions_df: Predictions dataframe

        Returns:
            ValidationResult
        """
        errors = []
        warnings = []
        details = {}

        # Check probability ranges
        if 'prediction_probability' in predictions_df.columns:
            probs = predictions_df['prediction_probability']

            # Check for values outside [0, 1]
            invalid_probs = ((probs < 0) | (probs > 1)).sum()
            if invalid_probs > 0:
                errors.append(f"Found {invalid_probs} invalid probability values")

            # Check distribution
            details['prob_stats'] = {
                'mean': float(probs.mean()),
                'std': float(probs.std()),
                'min': float(probs.min()),
                'max': float(probs.max())
            }

        # Check for missing predictions
        if 'prediction_flag' in predictions_df.columns:
            missing_preds = predictions_df['prediction_flag'].isnull().sum()
            if missing_preds > 0:
                warnings.append(f"Found {missing_preds} missing predictions")

        # Check class distribution
        if 'prediction_flag' in predictions_df.columns:
            class_dist = predictions_df['prediction_flag'].value_counts().to_dict()
            details['class_distribution'] = {str(k): v for k, v in class_dist.items()}

            # Warning if extremely imbalanced
            total = len(predictions_df)
            for class_val, count in class_dist.items():
                ratio = count / total
                if ratio > 0.95 or ratio < 0.05:
                    warnings.append(f"Extreme class imbalance detected: {class_val}={ratio:.2%}")

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            details=details
        )