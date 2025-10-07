"""
Manages the loading of all trained model artifacts from disk.
"""

import logging
from pathlib import Path
from typing import List

import joblib
import xgboost as xgb
from sklearn.preprocessing import OneHotEncoder

from config.settings import ModelSettings

logger = logging.getLogger(__name__)


class ModelManager:
    """
    A class to centralise loading and provide access to all model artifacts.
    """

    def __init__(self, settings: ModelSettings):
        """
        Initialises the ModelManager by loading all artifacts specified in settings.

        Args:
            settings: The model settings containing file paths for artifacts.
        """
        logger.info("Initialising ModelManager and loading artifacts...")
        self.settings = settings

        # Load all artifacts into memory upon initialisation
        self.model: xgb.Booster = self._load_artifact(Path(self.settings.path))
        self.one_hot_encoder: OneHotEncoder = self._load_artifact(
            Path(self.settings.ohe_path)
        )
        self.expected_columns: List[str] = self._load_artifact(
            Path(self.settings.expected_columns_path)
        )
        self.columns_to_drop: List[str] = self._load_artifact(
            Path(self.settings.columns_to_drop_path)
        )

        logger.info("All model artifacts loaded successfully.")

    @staticmethod
    def _load_artifact(path: Path):
        """
        A generic method to load a pickled artifact from a given path.

        Args:
            path: The file path to the artifact.

        Returns:
            The un-serialised Python object.
        """
        try:
            logger.info(f"Loading artifact from: {path}")
            artifact = joblib.load(path)
            return artifact
        except FileNotFoundError:
            logger.error(f"Fatal: Artifact file not found at {path}.")
            raise
        except Exception as e:
            logger.error(
                f"Fatal: An error occurred while loading artifact from {path}: {e}")
            raise