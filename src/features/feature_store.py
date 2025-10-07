"""
Central feature management and orchestration.
"""

import asyncio
import logging
from typing import Dict, Tuple, Any
import pandas as pd
import numpy as np

from src.features.alerts_features import AlertsFeatureGenerator
from src.features.account_features import AccountPartyFeatureGenerator
from src.features.loan_features import LoanFeatureGenerator
from src.features.risk_features import RiskFeatureGenerator
from src.core.exceptions import FeatureEngineeringError

logger = logging.getLogger(__name__)


class FeatureStore:
    """
    Centralised feature store for managing feature generation and assembly.
    Coordinates all feature generators and provides a unified interface.
    """

    def __init__(self, settings: Any):
        """
        Initialise the feature store.

        Args:
            settings: Application settings
        """
        self.settings = settings
        self.feature_generators = {}
        self.feature_cache = {}
        self.generation_reports = {}

    async def generate_all_features(
        self,
        cleaned_data: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """
        Generate all features from cleaned data.

        Args:
            cleaned_data: Dictionary of cleaned dataframes

        Returns:
            Dictionary of feature dataframes
        """
        logger.info("Starting feature generation for all datasets...")

        features = {}

        # Generate features in parallel where possible
        tasks = []

        # Alerts features
        if 'alerts' in cleaned_data and not cleaned_data['alerts'].empty:
            tasks.append(self._generate_features_async(
                'alerts',
                AlertsFeatureGenerator,
                cleaned_data['alerts']
            ))

        # Account/Party features
        if 'acc_prty' in cleaned_data and not cleaned_data['acc_prty'].empty:
            tasks.append(self._generate_features_async(
                'acc_prty',
                AccountPartyFeatureGenerator,
                cleaned_data['acc_prty']
            ))

        # Loan features
        if 'loans' in cleaned_data and not cleaned_data['loans'].empty:
            tasks.append(self._generate_features_async(
                'loans',
                LoanFeatureGenerator,
                cleaned_data['loans']
            ))

        # Risk features (returns multiple dataframes)
        if 'risk' in cleaned_data and not cleaned_data['risk'].empty:
            tasks.append(self._generate_risk_features_async(cleaned_data['risk']))

        # Execute all tasks
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for result in results:
                if isinstance(result, Exception):
                    logger.error(f"Feature generation failed: {result}")
                elif isinstance(result, dict):
                    features.update(result)
                elif isinstance(result, tuple):
                    name, df = result
                    features[name] = df

        # Log generation reports
        self._log_generation_reports()

        return features

    async def _generate_features_async(
        self,
        name: str,
        generator_class: type,
        data: pd.DataFrame
    ) -> Tuple[str, pd.DataFrame]:
        """
        Generate features asynchronously for a single dataset.

        Args:
            name: Name of the feature set
            generator_class: Feature generator class
            data: Input data

        Returns:
            Tuple of (name, generated_features)
        """
        try:
            # Get settings for this feature generator if available
            feature_settings = {}
            if hasattr(self.settings, 'features') and hasattr(self.settings.features, name):
                feature_settings = getattr(self.settings.features, name)

            generator = generator_class(data, feature_settings)
            features_df = generator.generate()

            # Store generation report
            self.generation_reports[name] = generator.get_generation_report()

            # Cache features
            self.feature_cache[name] = features_df

            return (name, features_df)

        except Exception as e:
            logger.error(f"Failed to generate {name} features: {e}")
            raise FeatureEngineeringError(f"Feature generation failed for {name}: {e}")

    async def _generate_risk_features_async(self, data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Generate risk features which returns multiple dataframes.

        Args:
            data: Risk data

        Returns:
            Dictionary of risk feature dataframes
        """
        try:
            feature_settings = {}
            if hasattr(self.settings, 'features') and hasattr(self.settings.features, 'risk'):
                feature_settings = self.settings.features.risk

            generator = RiskFeatureGenerator(data, feature_settings)
            risk_features = generator.generate()  # Returns dict

            # Store generation report
            self.generation_reports['risk'] = generator.get_generation_report()

            # Cache features
            self.feature_cache.update(risk_features)

            return risk_features

        except Exception as e:
            logger.error(f"Failed to generate risk features: {e}")
            raise FeatureEngineeringError(f"Risk feature generation failed: {e}")

    @staticmethod
    def assemble_features(features: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Assemble all features into a single dataframe for model input.

        Args:
            features: Dictionary of feature dataframes

        Returns:
            Assembled feature matrix
        """
        logger.info("Assembling final feature matrix...")

        try:
            # Start with alerts as base (contains party_key and metadata)
            if 'alerts' not in features or features['alerts'].empty:
                logger.warning("No alerts features available - cannot assemble features")
                return pd.DataFrame()

            final_df = features['alerts'].copy()

            # Merge account/party features
            if 'acc_prty' in features and not features['acc_prty'].empty:
                # First merge with loans if available
                acc_prty_df = features['acc_prty'].copy()

                if 'loans' in features and not features['loans'].empty:
                    # Merge on acc_key/loan_key
                    if 'acc_key' in acc_prty_df.columns:
                        acc_prty_df = acc_prty_df.merge(
                            features['loans'],
                            left_on='acc_key',
                            right_on='loan_key',
                            how='left',
                            suffixes=('', '_loan')
                        )

                # Group by party_key to get one record per party
                if 'party_key' in acc_prty_df.columns:
                    # Select numeric columns for aggregation
                    numeric_cols = acc_prty_df.select_dtypes(include=[np.number]).columns.tolist()
                    agg_dict = {col: 'first' for col in numeric_cols if col != 'party_key'}

                    # Add non-numeric columns with 'first' aggregation
                    non_numeric_cols = acc_prty_df.select_dtypes(exclude=[np.number]).columns.tolist()
                    for col in non_numeric_cols:
                        if col != 'party_key':
                            agg_dict[col] = 'first'

                    if agg_dict:
                        acc_prty_df = acc_prty_df.groupby('party_key', as_index=False).agg(agg_dict)

                # Merge with final dataframe
                final_df = final_df.merge(
                    acc_prty_df,
                    on='party_key',
                    how='left',
                    suffixes=('', '_acc')
                )

            # Merge risk features
            if 'risk_acc' in features and not features['risk_acc'].empty:
                if 'account_key' in final_df.columns:
                    final_df = final_df.merge(
                        features['risk_acc'],
                        on='account_key',
                        how='left',
                        suffixes=('', '_risk_acc')
                    )

            if 'risk_prty' in features and not features['risk_prty'].empty:
                final_df = final_df.merge(
                    features['risk_prty'],
                    on='party_key',
                    how='left',
                    suffixes=('', '_risk_prty')
                )

            # Remove duplicates and reset index
            final_df = final_df.drop_duplicates().reset_index(drop=True)

            logger.info(f"Feature assembly complete. Final shape: {final_df.shape}")
            logger.info(f"Final columns ({len(final_df.columns)}): {list(final_df.columns)[:20]}...")

            return final_df

        except Exception as e:
            logger.error(f"Failed to assemble features: {e}")
            raise FeatureEngineeringError(f"Feature assembly failed: {e}")

    def _log_generation_reports(self) -> None:
        """Log feature generation reports."""
        for name, report in self.generation_reports.items():
            logger.info(
                f"Feature generation report for {name}: "
                f"Total: {report.get('total_features', 0)}, "
                f"Successful: {report.get('successful', 0)}, "
                f"Failed: {report.get('failed', 0)}, "
                f"Success Rate: {report.get('success_rate', 0):.2%}"
            )

    def get_feature_metadata(self) -> Dict[str, Any]:
        """Get metadata about generated features."""
        metadata = {
            'total_feature_sets': len(self.feature_cache),
            'feature_sets': list(self.feature_cache.keys()),
            'generation_reports': self.generation_reports,
            'total_features': sum(
                len(df.columns) if not df.empty else 0
                for df in self.feature_cache.values()
            )
        }

        return metadata

    def clear_cache(self) -> None:
        """Clear the feature cache."""
        self.feature_cache.clear()
        self.generation_reports.clear()
        logger.info("Feature cache cleared")