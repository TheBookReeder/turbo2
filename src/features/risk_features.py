"""
Risk features generation for AML scoring.
"""

import pandas as pd
from typing import Dict, List
import logging

from src.features.base import BaseFeatureGenerator

logger = logging.getLogger(__name__)


class RiskFeatureGenerator(BaseFeatureGenerator):
    """
    Generate risk-related features including risk level changes.
    Splits features into account-level and party-level.
    """

    def get_required_columns(self) -> List[str]:
        """Get list of required columns."""
        return ['entity_key']

    def generate(self) -> Dict[str, pd.DataFrame]:
        """
        Generate risk features and split by entity type.

        Returns:
            Dictionary with 'risk_acc' and 'risk_prty' DataFrames
        """
        if self.df.empty:
            logger.warning("RiskFeatureGenerator: No data to process")
            return {
                'risk_acc': pd.DataFrame(),
                'risk_prty': pd.DataFrame()
            }

        logger.info("Generating risk features...")

        # Generate risk level change features
        risk_df = self._safe_feature_generation(self._risk_level_change,
                                                'risk_level_change')

        if risk_df is None or risk_df.empty:
            return {
                'risk_acc': pd.DataFrame(),
                'risk_prty': pd.DataFrame()
            }

        # Split into account and party level
        result = self._split_by_entity_type(risk_df)

        logger.info(
            f"Risk features generated. Account: {result['risk_acc'].shape}, Party: {result['risk_prty'].shape}")

        return result

    def _risk_level_change(self) -> pd.DataFrame:
        """Compute whether a risk level change occurred for each entity."""
        required_cols = ['entity_key', 'risk_level_code_cd']
        if not all(col in self.df.columns for col in required_cols):
            logger.warning(
                f"Missing required columns for risk level change: {required_cols}")
            return pd.DataFrame()

        temp_df = self.df[required_cols].copy()

        # Add ref_entity_sk if available for better grouping
        if 'ref_entity_sk' in self.df.columns:
            temp_df['ref_entity_sk'] = self.df['ref_entity_sk']
        else:
            # Use a dummy column if ref_entity_sk doesn't exist
            temp_df['ref_entity_sk'] = 1

        # Count unique risk levels per entity
        risk_counts = temp_df.groupby(
            ['entity_key', 'risk_level_code_cd']).size().reset_index(
            name='count')

        # Count distinct risk levels per entity
        distinct_levels = risk_counts.groupby('entity_key')[
            'risk_level_code_cd'].nunique().reset_index()
        distinct_levels.columns = ['entity_key', 'num_risk_levels']

        # Risk level change: entity has more than one risk level
        distinct_levels['risk_level_change'] = (
                    distinct_levels['num_risk_levels'] > 1).astype(int)

        # Get the most recent risk level
        if 'risk_level_code_cd' in self.df.columns:
            latest_risk = self.df.groupby('entity_key')[
                'risk_level_code_cd'].last().reset_index()
            latest_risk.columns = ['entity_key', 'current_risk_level']
            distinct_levels = distinct_levels.merge(latest_risk,
                                                    on='entity_key', how='left')

        return distinct_levels[['entity_key', 'risk_level_change']]

    def _split_by_entity_type(self, risk_df: pd.DataFrame) -> Dict[
        str, pd.DataFrame]:
        """Split risk features into account-level and party-level based on entity key prefix."""
        if 'entity_key' not in risk_df.columns:
            return {
                'risk_acc': pd.DataFrame(),
                'risk_prty': pd.DataFrame()
            }

        # Define account prefixes
        acc_prefixes = ['CA', 'CC', 'DS', 'LN', 'ND', 'SA']

        # Create mask for account-level entities
        acc_mask = risk_df['entity_key'].str[:2].isin(acc_prefixes)

        # Split into account and party dataframes
        risk_acc_df = risk_df[acc_mask].copy()
        risk_prty_df = risk_df[~acc_mask].copy()

        # Rename columns appropriately
        if not risk_acc_df.empty:
            risk_acc_df.rename(columns={
                'entity_key': 'account_key',
                'risk_level_change': 'acc_risk_level_change'
            }, inplace=True)

        if not risk_prty_df.empty:
            risk_prty_df.rename(columns={
                'entity_key': 'party_key',
                'risk_level_change': 'prty_risk_level_change'
            }, inplace=True)

        return {
            'risk_acc': risk_acc_df.reset_index(drop=True),
            'risk_prty': risk_prty_df.reset_index(drop=True)
        }

