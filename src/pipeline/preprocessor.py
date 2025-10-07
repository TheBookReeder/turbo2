"""
This module handles the preprocessing of raw data before it's fed to the model.
"""

import logging
from pathlib import Path
from typing import List, Tuple, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from config.settings import FeatureSettings, ModelSettings, ProcessingSettings

logger = logging.getLogger(__name__)


class Preprocessor:
    """
    A class to handle all data preprocessing steps.
    """

    def __init__(
            self,
            processing_settings: ProcessingSettings,
            feature_settings: FeatureSettings,
            model_settings: ModelSettings,
    ):
        """
        Initialises the Preprocessor.

        Args:
            processing_settings: Settings related to data processing.
            feature_settings: Settings related to features.
            model_settings: Settings related to the model artifacts.
        """
        self.processing_settings = processing_settings
        self.feature_settings = feature_settings
        self.model_settings = model_settings
        self.columns_to_drop: List[str] = self._load_columns_to_drop()
        self.one_hot_encoder: OneHotEncoder = self._load_one_hot_encoder()

    def _load_pickle(self, path: Path):
        """Loads a pickled object from the given path."""
        try:
            return joblib.load(path)
        except FileNotFoundError:
            logger.error(f"Artifact file not found at {path}")
            raise
        except Exception as e:
            logger.error(f"Error loading artifact from {path}: {e}")
            raise

    def _load_columns_to_drop(self) -> List[str]:
        """Loads the list of columns to be dropped."""
        drop_path = Path(self.model_settings.columns_to_drop_path)
        logger.info(f"Loading columns to drop from {drop_path}")
        return self._load_pickle(drop_path)

    def _load_one_hot_encoder(self) -> OneHotEncoder:
        """Loads the fitted OneHotEncoder object."""
        ohe_path = Path(self.model_settings.ohe_path)
        logger.info(f"Loading OneHotEncoder from {ohe_path}")
        return self._load_pickle(ohe_path)

    @staticmethod
    def clean_data(
            df_dict: Dict[str, pd.DataFrame], threshold: float
    ) -> Dict[str, pd.DataFrame]:
        """
        Cleans a dictionary of DataFrames by removing duplicates and dropping
        columns with a high proportion of missing values.

        Args:
            df_dict: A dictionary where keys are dataframe names and values are
                     the pandas DataFrames.
            threshold: The fraction of missing values above which a column
                       should be dropped.

        Returns:
            The dictionary of cleaned DataFrames.
        """
        logger.info("Starting initial data cleaning for all raw dataframes...")
        cleaned_dict = {}
        for df_name, df in df_dict.items():
            logger.debug(f"Cleaning dataframe: '{df_name}'")
            # Make a copy to avoid side effects
            df_cleaned = df.copy()

            # Drop duplicates
            initial_rows = len(df_cleaned)
            df_cleaned.drop_duplicates(keep="first", inplace=True)
            logger.debug(
                f"Dropped {initial_rows - len(df_cleaned)} duplicate rows from '{df_name}'."
            )

            # Get columns with missing data above the threshold
            null_fractions = df_cleaned.isnull().mean()
            missing_cols = null_fractions[null_fractions > threshold].index.tolist()

            if missing_cols:
                df_cleaned.drop(columns=missing_cols, inplace=True)
                logger.info(f"Dropped high-null columns from '{df_name}': {missing_cols}")

            cleaned_dict[df_name] = df_cleaned

        logger.info("Finished initial data cleaning.")
        return cleaned_dict

    def process(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Runs the full preprocessing pipeline on the input DataFrame.

        Args:
            df: The raw input DataFrame.

        Returns:
            A tuple containing:
                - The processed DataFrame ready for the model.
                - The metadata DataFrame.
        """
        logger.info(f"Starting preprocessing for {len(df)} rows.")

        # Make a copy to avoid modifying the original DataFrame
        df = df.copy()

        # Separate metadata before processing
        metadata_df = df[self.feature_settings.metadata_columns].copy()

        # 1. Handle missing values
        df = self._handle_missing_values(df)

        # 2. Encode categorical features
        df = self._encode_categorical(df)

        # 3. Drop unnecessary columns
        df = self._drop_columns(df)

        # 4. Ensure all required columns are present
        df = self._align_columns(df)

        logger.info(
            f"Finished preprocessing. Shape of processed data: {df.shape}")

        return df, metadata_df

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fills or drops rows/columns with missing values."""
        # Example: Fill numerical with median and categorical with mode
        for col in df.columns:
            if df[col].dtype == "object":
                df[col].fillna(df[col].mode()[0], inplace=True)
            elif np.issubdtype(df[col].dtype, np.number):
                df[col].fillna(df[col].median(), inplace=True)
        return df

    def _encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encodes categorical features using the pre-fitted OneHotEncoder."""
        cat_cols = self.feature_settings.categorical_columns

        # Ensure categorical columns exist in the dataframe
        cat_cols_present = [col for col in cat_cols if col in df.columns]

        if not cat_cols_present:
            logger.warning("No categorical columns found to encode.")
            return df

        logger.info(f"One-hot encoding columns: {cat_cols_present}")

        encoded_data = self.one_hot_encoder.transform(df[cat_cols_present])
        encoded_df = pd.DataFrame(
            encoded_data.toarray(),
            index=df.index,
            columns=self.one_hot_encoder.get_feature_names_out(
                cat_cols_present),
        )

        # Drop original categorical columns and join the new encoded ones
        df = df.drop(columns=cat_cols_present).join(encoded_df)
        return df

    def _drop_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drops columns that are not needed for the model."""
        cols_to_drop_present = [col for col in self.columns_to_drop if
                                col in df.columns]
        logger.info(f"Dropping {len(cols_to_drop_present)} columns.")
        return df.drop(columns=cols_to_drop_present)

    def _align_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aligns DataFrame columns with the model's expected columns."""
        expected_cols_path = Path(self.model_settings.expected_columns_path)
        expected_columns = self._load_pickle(expected_cols_path)

        missing_cols = set(expected_columns) - set(df.columns)
        if missing_cols:
            logger.warning(
                f"Missing expected columns, adding them with 0s: {missing_cols}")
            for c in missing_cols:
                df[c] = 0

        extra_cols = set(df.columns) - set(expected_columns)
        if extra_cols:
            logger.warning(f"Found extra columns, dropping them: {extra_cols}")
            df = df.drop(columns=list(extra_cols))

        return df[expected_columns]