"""
src/pipeline/validator.py
This module contains classes for data validation at various pipeline stages.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Any, Tuple

import pandas as pd
import numpy as np

from config.settings import Settings

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """A standardised container for the results of a validation check."""
    is_valid: bool
    errors: List[str]
    warnings: List[str]

    def __bool__(self):
        return self.is_valid


class DataFrameValidator:
    """
    Performs specific, reusable validation checks on a single DataFrame.
    """

    @staticmethod
    def validate_required_columns(
            df: pd.DataFrame, required_columns: List[str]
    ) -> Tuple[List[str], List[str]]:
        """Checks if all required columns are present."""
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            return [f"Missing required columns: {missing_columns}"], []
        return [], []

    @staticmethod
    def validate_null_values(
            df: pd.DataFrame, max_null_fraction: float = 0.95
    ) -> Tuple[List[str], List[str]]:
        """Checks for columns with a high percentage of null values."""
        high_null_cols = [
            col
            for col in df.columns
            if df[col].isnull().mean() > max_null_fraction
        ]
        if high_null_cols:
            msg = f"Columns with >{max_null_fraction:.0%} nulls: {high_null_cols}"
            return [], [msg]
        return [], []

    @staticmethod
    def validate_infinite_values(
            df: pd.DataFrame,
    ) -> Tuple[List[str], List[str]]:
        """Checks for columns containing infinite values."""
        numeric_cols = df.select_dtypes(include=np.number).columns
        inf_cols = [
            col for col in numeric_cols if np.isinf(df[col]).any()
        ]
        if inf_cols:
            return [], [f"Infinite values found in columns: {inf_cols}"]
        return [], []


class PipelineValidator:
    """
    Orchestrates validation checks at different points in the inference pipeline.
    This class is designed to be integrated into the InferenceRunner.
    """

    def __init__(self, settings: Settings):
        """
        Initialise the validator with application settings.

        Args:
            settings: The main Settings object for the application.
        """
        self.settings = settings
        self.df_validator = DataFrameValidator()

    def validate_raw_data(self, dataframes: Dict[str, pd.DataFrame]) -> ValidationResult:
        """
        Validates the raw DataFrames after being pulled from the source.

        Args:
            dataframes: A dictionary of raw input DataFrames, keyed by dataset name.

        Returns:
            A ValidationResult object. The pipeline should halt if is_valid is False.
        """
        errors, warnings = [], []
        expected_cols_map = self.settings.raw_data_validation.model_dump()

        for name, df in dataframes.items():
            if name not in expected_cols_map:
                warnings.append(f"No column validation configured for dataset: '{name}'")
                continue

            # Critical Error: Check for required raw columns
            expected_raw_cols = expected_cols_map[name]
            errs, warns = self.df_validator.validate_required_columns(df, expected_raw_cols)
            if errs:
                errors.extend([f"In dataset '{name}': {e}" for e in errs])

            # Warning: Check for high nulls
            errs, warns = self.df_validator.validate_null_values(
                df, self.settings.processing.missing_threshold
            )
            if warns:
                warnings.extend([f"In dataset '{name}': {w}" for w in warns])

        is_valid = len(errors) == 0
        if not is_valid:
            logger.error(f"Raw data validation failed: {errors}")
        return ValidationResult(is_valid, errors, warnings)

    def validate_processed_data(self, df: pd.DataFrame) -> ValidationResult:
        """
        Validates the DataFrame after feature engineering and preprocessing.

        Args:
            df: The processed DataFrame ready for the model.

        Returns:
            A ValidationResult object. The pipeline should halt if is_valid is False.
        """
        errors, warnings = [], []

        # Critical Error: Check that the processed data has the columns the model expects
        expected_model_cols = self.settings.model.get_expected_columns()  # Assumes a helper method
        errs, warns = self.df_validator.validate_required_columns(df,
                                                                  expected_model_cols)
        errors.extend(errs)
        warnings.extend(warns)

        # Warning: Check for infinite values created during feature engineering
        errs, warns = self.df_validator.validate_infinite_values(df)
        errors.extend(errs)
        warnings.extend(warns)

        is_valid = len(errors) == 0
        if not is_valid:
            logger.error(f"Processed data validation failed: {errors}")
        return ValidationResult(is_valid, errors, warnings)

    def validate_predictions(self,
                             predictions_df: pd.DataFrame) -> ValidationResult:
        """
        Validates the final DataFrame containing model predictions.

        Args:
            predictions_df: The DataFrame with prediction outputs.

        Returns:
            A ValidationResult object. This is mostly for logging/monitoring.
        """
        errors, warnings = [], []

        # Critical Error: Check for required output columns
        errs, warns = self.df_validator.validate_required_columns(
            predictions_df, self.settings.features.output_columns
        )
        errors.extend(errs)
        warnings.extend(warns)

        # Warning: Check that prediction probabilities are in the [0, 1] range
        if 'prediction_probability' in predictions_df.columns:
            probs = predictions_df['prediction_probability']
            if not probs.between(0, 1).all():
                warnings.append(
                    "Some prediction probabilities are outside the [0, 1] range.")

        is_valid = len(errors) == 0
        return ValidationResult(is_valid, errors, warnings)