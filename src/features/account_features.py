"""
Account and party features generation for AML scoring.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import List
import logging

from src.features.base import BaseFeatureGenerator

logger = logging.getLogger(__name__)


class AccountPartyFeatureGenerator(BaseFeatureGenerator):
    """Generate account and party-related features from account data."""

    def get_required_columns(self) -> List[str]:
        """Get list of required columns."""
        return ['party_key', 'account_key']

    def generate(self) -> pd.DataFrame:
        """Generate all account/party features."""
        if self.df.empty:
            logger.warning("AccountPartyFeatureGenerator: No data to process")
            return pd.DataFrame()

        logger.info("Generating account/party features...")

        # Start with flag columns
        features_df = self._safe_feature_generation(self._extract_flag_cols,
                                                    'flag_columns')
        if features_df is None or features_df.empty:
            features_df = pd.DataFrame(
                {'party_key': self.df['party_key'].unique()})

        # Add account statistics
        num_accounts = self._safe_feature_generation(self._num_accounts,
                                                     'num_accounts')
        if num_accounts is not None:
            features_df = features_df.merge(num_accounts, on='party_key',
                                            how='left')

        # Add account value features
        acc_value = self._safe_feature_generation(self._total_acc_value,
                                                  'account_value')
        if acc_value is not None:
            features_df = features_df.merge(acc_value, on='party_key',
                                            how='left')

        # Add product diversity
        products = self._safe_feature_generation(self._num_unique_products,
                                                 'unique_products')
        if products is not None:
            features_df = features_df.merge(products, on='party_key',
                                            how='left')

        # Add account classification features
        acc_class = self._safe_feature_generation(self._acc_class,
                                                  'account_classification')
        if acc_class is not None:
            features_df = features_df.merge(acc_class, on='party_key',
                                            how='left')

        # Add tenure features
        party_tenure = self._safe_feature_generation(self._party_duration,
                                                     'party_tenure')
        if party_tenure is not None:
            features_df = features_df.merge(party_tenure, on='party_key',
                                            how='left')

        acc_tenure = self._safe_feature_generation(self._acc_tenure,
                                                   'account_tenure')
        if acc_tenure is not None:
            features_df = features_df.merge(acc_tenure, on='party_key',
                                            how='left')

        # Add dependents flag
        if 'number_of_dependents' in self.df.columns:
            features_df['has_dependents'] = self._safe_feature_generation(
                self._has_dependents, 'has_dependents'
            )

        # Add account type category
        if 'account_type_desc' in self.df.columns:
            features_df[
                'account_type_category'] = self._safe_feature_generation(
                self._cat_acc_type, 'account_type_category'
            )

        # Add account key for merging with loans
        if 'account_key' in self.df.columns:
            features_df['acc_key'] = features_df['account_key'].apply(
                lambda x: x[3:] if isinstance(x, str) and len(x) > 3 else x
            )

        logger.info(
            f"Account/party feature generation complete. Shape: {features_df.shape}")
        return features_df

    def _num_accounts(self) -> pd.DataFrame:
        """Calculate the number of unique accounts per party."""
        if 'party_key' not in self.df.columns or 'account_key' not in self.df.columns:
            return pd.DataFrame()

        num_accs = self.df.groupby('party_key')[
            'account_key'].nunique().reset_index()
        num_accs.columns = ['party_key', 'unique_accounts']
        return num_accs

    def _extract_flag_cols(self) -> pd.DataFrame:
        """Extract binary flag columns (0/1) from the dataset."""
        # Identify flag columns
        flag_cols = []
        for col in self.df.columns:
            if self.df[col].dtype in ['int64', 'float64']:
                unique_vals = self.df[col].dropna().unique()
                if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
                    flag_cols.append(col)

        # Remove key columns
        flag_cols = [col for col in flag_cols if
                     'sk' not in col.lower() and 'key' not in col.lower()]

        if not flag_cols or 'party_key' not in self.df.columns:
            return pd.DataFrame()

        # Group by party_key and take max of flag columns
        flags_df = self.df[['party_key'] + flag_cols].groupby(
            'party_key').max().reset_index()

        # Also keep account_key if available
        if 'account_key' in self.df.columns:
            acc_keys = self.df.groupby('party_key')[
                'account_key'].first().reset_index()
            flags_df = flags_df.merge(acc_keys, on='party_key', how='left')

        return flags_df

    def _total_acc_value(self) -> pd.DataFrame:
        """Calculate the total account value for each party."""
        if 'acct_curr_st_account_value' not in self.df.columns:
            return pd.DataFrame()

        temp_df = self.df.copy()
        temp_df['acct_curr_st_account_value'] = pd.to_numeric(
            temp_df['acct_curr_st_account_value'], errors='coerce'
        ).fillna(0)

        total_value = temp_df.groupby('party_key')[
            'acct_curr_st_account_value'].sum().reset_index()
        total_value.columns = ['party_key', 'total_account_value']

        return total_value

    def _num_unique_products(self) -> pd.DataFrame:
        """Count the number of unique account products per party."""
        if 'account_product_sk' not in self.df.columns:
            return pd.DataFrame()

        num_prod = self.df.groupby('party_key')[
            'account_product_sk'].nunique().reset_index()
        num_prod.columns = ['party_key', 'unique_products']

        return num_prod

    def _acc_class(self) -> pd.DataFrame:
        """Derive account classification and value category."""
        if 'account_classification_desc' not in self.df.columns:
            return pd.DataFrame()

        temp_df = self.df.copy()

        # Extract classification and value
        temp_df['acc_classification'] = temp_df[
            'account_classification_desc'].apply(
            lambda x: str(x).split('(')[0].strip() if pd.notna(x) else 'Unknown'
        )

        temp_df['acc_value_desc'] = temp_df[
            'account_classification_desc'].apply(
            lambda x: str(x).split('(')[1].split(')')[0] if pd.notna(
                x) and '(' in str(x) else 'Unknown'
        )

        # Create pivot tables
        if 'party_key' in temp_df.columns:
            # Pivot by classification type
            class_pivot = temp_df.pivot_table(
                values='account_key',
                index='party_key',
                columns='acc_classification',
                aggfunc='count',
                fill_value=0
            ).reset_index()

            # Pivot by value description
            value_pivot = temp_df.pivot_table(
                values='account_key',
                index='party_key',
                columns='acc_value_desc',
                aggfunc='count',
                fill_value=0
            ).reset_index()

            # Merge both
            result = class_pivot.merge(value_pivot, on='party_key', how='outer')

            # Also add classification and value as categorical features
            most_common_class = temp_df.groupby('party_key')[
                'acc_classification'].agg(lambda x: x.mode()[
                0] if not x.empty else 'Unknown').reset_index()
            most_common_class.columns = ['party_key', 'classification_type']

            most_common_value = temp_df.groupby('party_key')[
                'acc_value_desc'].agg(lambda x: x.mode()[
                0] if not x.empty else 'Unknown').reset_index()
            most_common_value.columns = ['party_key', 'account_value']

            result = result.merge(most_common_class, on='party_key', how='left')
            result = result.merge(most_common_value, on='party_key', how='left')

            return result

        return pd.DataFrame()

    def _party_duration(self) -> pd.DataFrame:
        """Calculate how long a party has been active in months."""
        if 'party_effective_date' not in self.df.columns:
            return pd.DataFrame()

        temp_df = self.df[['party_key', 'party_effective_date']].copy()
        temp_df['party_effective_date'] = pd.to_datetime(
            temp_df['party_effective_date'], errors='coerce')

        # Calculate tenure
        current_date = datetime.now()
        temp_df['party_tenure'] = temp_df['party_effective_date'].apply(
            lambda x: self.diff_month(current_date, x) if pd.notna(
                x) else np.nan
        )

        # Get max tenure per party
        result = temp_df.groupby('party_key')[
            'party_tenure'].max().reset_index()

        return result

    def _acc_tenure(self) -> pd.DataFrame:
        """Calculate how long accounts have been open in months."""
        required_cols = ['acc_effective_date']
        if not all(col in self.df.columns for col in required_cols):
            return pd.DataFrame()

        temp_df = self.df.copy()
        temp_df['acc_effective_date'] = pd.to_datetime(
            temp_df['acc_effective_date'], errors='coerce')

        # Calculate duration
        current_date = datetime.now()
        if 'acc_expiration_date' in temp_df.columns:
            temp_df['acc_expiration_date'] = pd.to_datetime(
                temp_df['acc_expiration_date'], errors='coerce')
            temp_df['acc_duration'] = temp_df.apply(
                lambda x: self.diff_month(x['acc_expiration_date'],
                                          x['acc_effective_date'])
                if pd.notna(x['acc_expiration_date']) and pd.notna(
                    x['acc_effective_date'])
                else self.diff_month(current_date, x['acc_effective_date'])
                if pd.notna(x['acc_effective_date'])
                else np.nan,
                axis=1
            )
        else:
            temp_df['acc_duration'] = temp_df['acc_effective_date'].apply(
                lambda x: self.diff_month(current_date, x) if pd.notna(
                    x) else np.nan
            )

        # Get average account duration per party
        result = temp_df.groupby('party_key')[
            'acc_duration'].mean().reset_index()
        result.columns = ['party_key', 'avg_acc_duration']

        return result

    def _has_dependents(self) -> pd.Series:
        """Determine if a party has one or more dependents."""
        if 'number_of_dependents' not in self.df.columns:
            return pd.Series()

        temp_df = self.df.copy()
        temp_df['number_of_dependents'] = pd.to_numeric(
            temp_df['number_of_dependents'], errors='coerce').fillna(0)
        temp_df['has_dependents'] = (
                    temp_df['number_of_dependents'] >= 1).astype(int)

        return temp_df.groupby('party_key')['has_dependents'].max()

    def _cat_acc_type(self) -> pd.Series:
        """Clean and categorize account_type_desc column."""
        if 'account_type_desc' not in self.df.columns:
            return pd.Series()

        temp_df = self.df.copy()
        temp_df['account_type_desc'] = temp_df['account_type_desc'].astype(
            str).str.lower().str.strip()

        # Words to remove from descriptions
        remove_words = [
            'small', 'medium', 'large', 'wealth', 'private banking',
            'unclassified', 'mass market', 'affluent / elite', 'low income'
        ]
        pattern = '|'.join(remove_words)

        temp_df['account_type_category'] = temp_df['account_type_desc'].replace(
            pattern, '', regex=True
        ).str.strip().str.capitalize()

        # Get most common type per party
        return temp_df.groupby('party_key')['account_type_category'].agg(
            lambda x: x.mode()[0] if not x.empty else 'Unknown'
        )
