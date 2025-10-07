"""
Handles the generation of model explanations using SHAP.
"""

import logging
from typing import Dict, Any

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from config.settings import ExplanationSettings, FeatureSettings

logger = logging.getLogger(__name__)


class ModelExplainer:
    """
    A class to generate SHAP-based explanations for model predictions.
    """

    def __init__(
        self,
        model: xgb.Booster,
        settings: ExplanationSettings,
        feature_settings: FeatureSettings,
    ):
        """
        Initialises the Explainer.

        Args:
            model: The trained XGBoost model.
            settings: The explanation settings.
            feature_settings: The feature settings, used for column names.
        """
        if not settings.enabled:
            logger.warning("Explanations are disabled in the settings.")
            return

        self.model = model
        self.settings = settings
        self.feature_settings = feature_settings
        self.explainer = self._create_explainer()

    def _create_explainer(self) -> shap.TreeExplainer:
        """Creates a SHAP TreeExplainer for the model."""
        logger.info(f"Initialising SHAP explainer with method: {self.settings.method}")
        # Using masker=False because we are passing a DataFrame directly
        return shap.TreeExplainer(self.model, masker=False)

    def explain(self, data: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
        """
        Generates explanations for the given data.

        Args:
            data: The preprocessed feature data used for prediction.
            metadata: The corresponding metadata (e.g., alert_id, party_key).

        Returns:
            A DataFrame containing the top N feature explanations for each prediction.
        """
        if not self.settings.enabled:
            return pd.DataFrame()

        logger.info(f"Generating SHAP explanations for {len(data)} rows.")

        try:
            # Calculate SHAP values for each prediction
            shap_values = self.explainer.shap_values(data)
        except Exception as e:
            logger.error(f"Error during SHAP value calculation: {e}")
            raise

        # Create a DataFrame from the SHAP values
        shap_df = pd.DataFrame(shap_values, columns=data.columns, index=data.index)

        explanations = []
        # Process explanations for each instance (row)
        for i in range(len(shap_df)):
            # Get the top N most influential features
            top_features = (
                shap_df.iloc[i]
                .abs()
                .sort_values(ascending=False)
                .head(self.settings.top_n)
            )

            for feature_name in top_features.index:
                explanation: Dict[str, Any] = {
                    "feature_name": feature_name,
                    "feature_value": data.loc[i, feature_name],
                    "contribution_score": shap_df.loc[i, feature_name],
                }
                # Add metadata to each explanation row
                for col in self.feature_settings.metadata_columns:
                    if col in metadata.columns:
                        explanation[col] = metadata.loc[i, col]

                explanations.append(explanation)

        logger.info(
            f"Successfully generated {len(explanations)} explanation records."
        )

        # Create the final DataFrame and ensure it has the correct columns
        explanation_df = pd.DataFrame(explanations)
        return self._format_output(explanation_df)

    def _format_output(self, df: pd.DataFrame) -> pd.DataFrame:
        """Formats the explanation DataFrame to match the expected output schema."""
        # Add common explanation metadata
        df["explanation_method"] = self.settings.method
        # Reorder and select columns based on settings
        output_cols = [
            col for col in self.feature_settings.explanation_columns if col in df.columns
        ]
        return df[output_cols]