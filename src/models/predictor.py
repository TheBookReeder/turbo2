"""
Handles loading the trained model and making predictions.
"""

import logging
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import OneHotEncoder

from config.settings import ModelSettings

logger = logging.getLogger(__name__)


class Predictor:
    """
    A class to load the trained model and make predictions.
    """

    def __init__(self, settings: ModelSettings):
        """
        Initialises the Predictor by loading the model and other artifacts.

        Args:
            settings: The model settings.
        """
        self.settings = settings
        self.model: xgb.Booster = self._load_model()
        self.one_hot_encoder: OneHotEncoder = self._load_ohe()
        self.expected_columns: list[str] = self._load_expected_columns()

    @staticmethod
    def _load_pickle(path: Path):
        """Loads a pickled object from the given path."""
        try:
            return joblib.load(path)
        except FileNotFoundError:
            logger.error(f"Artifact file not found at {path}")
            raise
        except Exception as e:
            logger.error(f"Error loading artifact from {path}: {e}")
            raise

    def _load_model(self) -> xgb.Booster:
        """Loads the XGBoost model."""
        model_path = Path(self.settings.path)
        logger.info(f"Loading model from {model_path}")
        return self._load_pickle(model_path)

    def _load_ohe(self) -> OneHotEncoder:
        """Loads the one-hot encoder."""
        ohe_path = Path(self.settings.ohe_path)
        logger.info(f"Loading one-hot encoder from {ohe_path}")
        return self._load_pickle(ohe_path)

    def _load_expected_columns(self) -> list[str]:
        """Loads the list of expected columns."""
        columns_path = Path(self.settings.expected_columns_path)
        logger.info(f"Loading expected columns from {columns_path}")
        return self._load_pickle(columns_path)

    def predict(self, data: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        """
        Makes predictions on the given data.

        Args:
            data: The preprocessed data to make predictions on.

        Returns:
            A tuple containing the prediction labels and probabilities.
        """
        logger.info(f"Making predictions on {len(data)} rows")

        # Ensure the data has the expected columns
        if not all(col in data.columns for col in self.expected_columns):
            missing_cols = set(self.expected_columns) - set(data.columns)
            raise ValueError(f"Missing expected columns: {missing_cols}")

        # Reorder columns to match the training data
        data = data[self.expected_columns]

        # Get prediction probabilities
        try:
            dmatrix = xgb.DMatrix(data)
            probabilities = self.model.predict(dmatrix)
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            raise

        # Get prediction labels based on the threshold
        labels = (probabilities >= self.settings.threshold).astype(int)

        logger.info(f"Finished making predictions")
        return pd.Series(labels), pd.Series(probabilities)