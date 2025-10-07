"""
Base class for all feature generators with common functionality.
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Union
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class BaseFeatureGenerator(ABC):
    """
    Abstract base class for feature generators.
    Provides common functionality and enforces consistent interface.
    """

    def __init__(self, df: pd.DataFrame, settings: Optional[Dict[str, Any]] = None):
        """
        Initialize the feature generator.

        Args:
            df: Input dataframe
            settings: Optional configuration settings
        """
        self.original_df = df.copy()
        self.df = df.copy()
        self.settings = settings or {}
        self.generated_features = {}

        # Validate input data
        self._validate_input()

        logger.info(f"{self.__class__.__name__} initialized with {len(df)} rows")

    def _validate_input(self) -> None:
        """Validate the input dataframe."""
        if self.df.empty:
            logger.warning(f"{self.__class__.__name__}: Input dataframe is empty")
            return

        required_columns = self.get_required_columns()
        missing_columns = set(required_columns) - set(self.df.columns)

        if missing_columns:
            logger.warning(
                f"{self.__class__.__name__}: Missing columns {missing_columns}. "
                "Some features may not be generated."
            )

    @abstractmethod
    def get_required_columns(self) -> List[str]:
        """Get list of required columns for this feature generator."""
        pass

    @abstractmethod
    def generate(self) -> pd.DataFrame:
        """Generate all features for this generator."""
        pass

    def _safe_feature_generation(
        self,
        feature_func: callable,
        feature_name: str,
        *args,
        **kwargs
    ) -> Optional[Union[pd.Series, pd.DataFrame]]:
        """
        Safely execute a feature generation function with error handling.

        Args:
            feature_func: Function to generate the feature
            feature_name: Name of the feature being generated
            *args: Positional arguments for feature_func
            **kwargs: Keyword arguments for feature_func

        Returns:
            Generated feature series/dataframe or None on failure
        """
        try:
            result = feature_func(*args, **kwargs)
            self.generated_features[feature_name] = True
            logger.debug(f"Successfully generated feature: {feature_name}")
            return result
        except Exception as e:
            logger.error(f"Failed to generate feature '{feature_name}': {e}")
            self.generated_features[feature_name] = False
            return None

    @staticmethod
    def diff_month(d1: datetime, d2: datetime) -> int:
        """Calculate the difference in months between two dates."""
        return (d1.year - d2.year) * 12 + d1.month - d2.month

    def get_generation_report(self) -> Dict[str, Any]:
        """Get a report of feature generation results."""
        total_features = len(self.generated_features)
        successful = sum(1 for v in self.generated_features.values() if v)
        failed = total_features - successful

        return {
            'generator': self.__class__.__name__,
            'total_features': total_features,
            'successful': successful,
            'failed': failed,
            'success_rate': successful / total_features if total_features > 0 else 0,
            'features': self.generated_features
        }