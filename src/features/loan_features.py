"""
Loan features generation for AML scoring.
"""

import pandas as pd
import logging
from datetime import datetime
from dateutil.relativedelta import relativedelta
from typing import List

from src.features.base import BaseFeatureGenerator

logger = logging.getLogger(__name__)


class LoanFeatureGenerator(BaseFeatureGenerator):
    """Generate engineered features from loan data."""

    def get_required_columns(self) -> List[str]:
        """Get list of required columns."""
        return ['loan_key']

    def generate(self) -> pd.DataFrame:
        """Generate all loan features."""
        if self.df.empty:
            logger.warning("LoanFeatureGenerator: No data to process")
            return pd.DataFrame()

        logger.info("Generating loan features...")

        # Initialize with loan description
        loan_df = self._safe_feature_generation(self._loan_desc,
                                                'loan_description')
        if loan_df is None or loan_df.empty:
            loan_df = pd.DataFrame({'loan_key': self.df['loan_key'].unique()})

        # Add loan status
        loan_status = self._safe_feature_generation(self._loan_active_status,
                                                    'loan_status')
        if loan_status is not None:
            loan_df['loan_active_status'] = loan_status
            loan_df['loan_status'] = loan_df['loan_active_status'].map(
                {'Active': 1, 'Inactive': 0}
            ).fillna(0)

        # Add remaining term
        remaining_term = self._safe_feature_generation(self._remaining_term,
                                                       'remaining_term')
        if remaining_term is not None:
            loan_df['anticipated_rem_term'] = remaining_term

        # Add arrears flag
        arrears = self._safe_feature_generation(self._arrears, 'arrears')
        if arrears is not None:
            loan_df['arrears'] = arrears

        # Add outstanding balance and early settlement flags
        outstanding = self._safe_feature_generation(
            self._outstanding_and_early_settlement,
            'outstanding_settlement'
        )
        if outstanding is not None:
            loan_df = loan_df.merge(outstanding, on='loan_key', how='left')

        # Select final columns
        final_cols = [
            'loan_key', 'account_sk', 'loan_desc', 'anticipated_rem_term',
            'arrears', 'loan_status', 'loan_bal_outstanding',
            'is_early_settlement'
        ]

        available_cols = [col for col in final_cols if col in loan_df.columns]
        loan_feat_df = loan_df[available_cols].copy()

        loan_feat_df.drop_duplicates(inplace=True)
        loan_feat_df.reset_index(drop=True, inplace=True)

        logger.info(
            f"Loan feature generation complete. Shape: {loan_feat_df.shape}")
        return loan_feat_df

    def _remaining_term(self) -> pd.Series:
        """Calculate remaining loan term in months."""
        if 'anticipated_settlement_date' not in self.df.columns:
            return pd.Series()

        temp_df = self.df[['anticipated_settlement_date']].copy()
        temp_df['anticipated_settlement_date'] = pd.to_datetime(
            temp_df['anticipated_settlement_date'], errors='coerce'
        )

        current_date = datetime.now()
        temp_df['RemainingTerm'] = temp_df['anticipated_settlement_date'].apply(
            lambda x: (
                    relativedelta(x, current_date).months +
                    relativedelta(x, current_date).years * 12
            ) if pd.notna(x) and x > current_date else 0
        )

        return temp_df['RemainingTerm']

    def _loan_desc(self) -> pd.DataFrame:
        """Extract loan description from loan status description."""
        if 'loan_status_desc' not in self.df.columns:
            return pd.DataFrame()

        temp_df = self.df.copy()
        temp_df['loan_desc'] = temp_df['loan_status_desc'].apply(
            lambda x: str(x).split('-')[0].strip()
            if pd.notna(x) and '-' in str(x)
            else str(x) if pd.notna(x) else 'Unknown'
        )

        result = temp_df[['loan_key', 'loan_desc']].copy()

        # Add account_sk if available
        if 'account_sk' in temp_df.columns:
            result['account_sk'] = temp_df['account_sk']

        return result

    def _loan_active_status(self) -> pd.Series:
        """Extract active/inactive status from loan status description."""
        if 'loan_status_desc' not in self.df.columns:
            return pd.Series()

        temp_df = self.df.copy()
        temp_df['loan_active_status'] = temp_df['loan_status_desc'].apply(
            lambda x: str(x).split('-')[1].strip()
            if pd.notna(x) and '-' in str(x) and len(str(x).split('-')) > 1
            else 'Unknown'
        )

        return temp_df['loan_active_status']

    def _arrears(self) -> pd.Series:
        """Flag loans that are in arrears."""
        if 'delinquency_status' not in self.df.columns:
            return pd.Series()

        temp_df = self.df.copy()
        temp_df['delinquency_status'] = temp_df['delinquency_status'].astype(
            str).str.strip().str.upper()
        temp_df['arrears_flag'] = (
                    temp_df['delinquency_status'] == 'IN ARREARS').astype(int)

        return temp_df['arrears_flag']

    def _early_settlement_flag(self, df: pd.DataFrame) -> pd.Series:
        """Identify loans settled early."""
        required_cols = ['loan_bal_outstanding', 'anticipated_settlement_date']
        if not all(col in df.columns for col in required_cols):
            return pd.Series()

        temp_df = df.copy()
        temp_df['anticipated_settlement_date'] = pd.to_datetime(
            temp_df['anticipated_settlement_date'], errors='coerce'
        )

        current_date = datetime.now()

        # Early settlement: zero balance with future settlement date
        temp_df['is_early_settlement'] = (
                (pd.to_numeric(temp_df['loan_bal_outstanding'],
                               errors='coerce') == 0) &
                (temp_df['anticipated_settlement_date'] > current_date)
        ).astype(int)

        return temp_df['is_early_settlement']

    def _outstanding_and_early_settlement(self) -> pd.DataFrame:
        """Generate flags for outstanding balances and early settlements."""
        result_df = pd.DataFrame({'loan_key': self.df['loan_key']})

        # Outstanding balance flag
        if 'outstanding_loan_balance' in self.df.columns:
            temp_df = self.df.copy()
            temp_df['outstanding_loan_balance'] = pd.to_numeric(
                temp_df['outstanding_loan_balance'], errors='coerce'
            ).fillna(0)
            result_df['loan_bal_outstanding'] = (
                        temp_df['outstanding_loan_balance'] > 0).astype(int)
        elif 'loan_bal_outstanding' in self.df.columns:
            temp_df = self.df.copy()
            temp_df['loan_bal_outstanding'] = pd.to_numeric(
                temp_df['loan_bal_outstanding'], errors='coerce'
            ).fillna(0)
            result_df['loan_bal_outstanding'] = (
                        temp_df['loan_bal_outstanding'] > 0).astype(int)

        # Early settlement flag
        early_settlement = self._early_settlement_flag(self.df)
        if not early_settlement.empty:
            result_df['is_early_settlement'] = early_settlement

        return result_df
