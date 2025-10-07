"""
Alerts specific feature generation
"""

import xml.etree.ElementTree as ET
from functools import reduce
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
import logging

from src.features.base import BaseFeatureGenerator
from src.core.exceptions import FeatureEngineeringError

logger = logging.getLogger(__name__)


class AlertsFeatureGenerator(BaseFeatureGenerator):
    """
    Generate features from alerts data for AML scoring.

    This class processes alert data including XML parsing, risk categorization,
    and temporal features.
    """

    # Class-level constants
    EXPECTED_COLUMNS = [
        'html_file_key', 'alert_date', 'alert_type_id',
        'status_id', 'closed_date', 'create_date',
        'score', 'alert_id', 'p33', 'p37', 'p42', 'p46',
        'p48', 'p49'
    ]

    XML_KEY_COLUMNS = ['customer_id', 'alert_score', 'detection_trans_types']

    def __init__(self, df: pd.DataFrame, settings: Optional[Dict] = None):
        """
        Initialize the AlertsFeatureGenerator.

        Args:
            df: Input dataframe containing alert data
            settings: Optional configuration settings
        """
        # Filter to available columns
        available_cols = [col for col in self.EXPECTED_COLUMNS if col in df.columns]
        filtered_df = df[available_cols].copy()

        # Rename party key column if present
        if 'p33' in filtered_df.columns:
            filtered_df.rename(columns={'p33': 'party_key'}, inplace=True)

        # Filter to ZA region only
        if 'party_key' in filtered_df.columns:
            filtered_df.dropna(subset=['party_key'], inplace=True)
            filtered_df = filtered_df[filtered_df['party_key'].str.contains('ZA', na=False)]

        super().__init__(filtered_df, settings)

    def get_required_columns(self) -> List[str]:
        """Get list of required columns."""
        return ['party_key', 'alert_id', 'alert_date']

    def generate(self) -> pd.DataFrame:
        """
        Generate all alert-related features.

        Returns:
            DataFrame containing all generated alert features
        """
        logger.info("Starting alert feature generation...")

        feature_dfs = []

        # Parse XML data if available
        if 'html_file_key' in self.df.columns:
            xml_features = self._safe_feature_generation(
                self._parse_xml_alerts,
                'xml_features'
            )
            if xml_features is not None:
                feature_dfs.append(xml_features)

        # Generate temporal features
        temporal_features = self._safe_feature_generation(
            self._generate_temporal_features,
            'temporal_features'
        )
        if temporal_features is not None:
            feature_dfs.append(temporal_features)

        # Generate aggregation features
        agg_features = self._safe_feature_generation(
            self._generate_aggregation_features,
            'aggregation_features'
        )
        if agg_features is not None:
            feature_dfs.append(agg_features)

        # Generate risk categorization
        risk_features = self._safe_feature_generation(
            self._generate_risk_features,
            'risk_features'
        )
        if risk_features is not None:
            feature_dfs.append(risk_features)

        # Generate customer categorization
        customer_features = self._safe_feature_generation(
            self._generate_customer_features,
            'customer_features'
        )
        if customer_features is not None:
            feature_dfs.append(customer_features)

        # Merge all features
        if not feature_dfs:
            logger.warning("No alert features were generated")
            return pd.DataFrame()

        # Merge all feature dataframes
        final_features = reduce(
            lambda left, right: pd.merge(left, right, on='party_key', how='outer'),
            feature_dfs
        )

        # Add base columns
        base_cols = ['status_id', 'alert_date', 'p49', 'alert_id']
        for col in base_cols:
            if col in self.df.columns and col not in final_features.columns:
                final_features = final_features.merge(
                    self.df[['party_key', col]].drop_duplicates(),
                    on='party_key',
                    how='left'
                )

        final_features.drop_duplicates(inplace=True)
        logger.info(f"Alert feature generation completed. Shape: {final_features.shape}")

        return final_features

    def _parse_xml_alerts(self) -> pd.DataFrame:
        """
        Parse XML data from html_file_key column.

        Returns:
            DataFrame with parsed XML features
        """
        parsed_data = []

        for idx, xml_data in self.df['html_file_key'].items():
            if not xml_data or not isinstance(xml_data, str):
                continue

            try:
                parsed_row = self._parse_single_xml(xml_data)
                if parsed_row:
                    parsed_row['original_index'] = idx
                    parsed_data.append(parsed_row)
            except ET.ParseError as e:
                logger.warning(f"Failed to parse XML at index {idx}: {e}")
                continue

        if not parsed_data:
            return pd.DataFrame()

        parsed_df = pd.DataFrame(parsed_data)

        # Map back to party_key
        parsed_df = parsed_df.merge(
            self.df[['party_key']].reset_index(),
            left_on='original_index',
            right_on='index',
            how='left'
        )

        # Process transaction types
        if 'detection_trans_types' in parsed_df.columns:
            parsed_df['no_transaction_types'] = parsed_df['detection_trans_types'].apply(
                lambda x: len(x.split(',')) if pd.notna(x) and x != '0' else 0
            )

        # Convert alert_score to numeric
        if 'alert_score' in parsed_df.columns:
            parsed_df['alert_score'] = pd.to_numeric(parsed_df['alert_score'], errors='coerce')

        return parsed_df.groupby('party_key').agg({
            'alert_score': 'max',
            'no_transaction_types': 'max'
        }).reset_index()

    def _parse_single_xml(self, xml_string: str) -> Dict:
        """Parse a single XML string and extract relevant fields."""
        root = ET.fromstring(xml_string)
        parsed_data = {}

        def extract_from_element(element, path=""):
            new_path = f"{path}/{element.tag}" if path else element.tag

            if element.text and element.text.strip():
                # Check if this is a field we're interested in
                tag = element.tag.lower()
                if tag in [col.lower() for col in self.XML_KEY_COLUMNS]:
                    parsed_data[element.tag] = element.text.strip()

            for child in element:
                extract_from_element(child, new_path)

        extract_from_element(root)

        # Rename customer_id to party_key if present
        if 'customer_id' in parsed_data:
            parsed_data['party_key'] = parsed_data.pop('customer_id')

        return parsed_data

    def _generate_temporal_features(self) -> pd.DataFrame:
        """Generate time-based features from alert dates."""
        temp_df = self.df.copy()

        # Convert dates to datetime
        date_columns = ['create_date', 'closed_date', 'alert_date']
        for col in date_columns:
            if col in temp_df.columns:
                temp_df[col] = pd.to_datetime(temp_df[col], errors='coerce', utc=True)

        features = {}

        # Calculate alert open days
        if 'create_date' in temp_df.columns and 'closed_date' in temp_df.columns:
            # Fill null closed dates with current time + 2 hours
            current_time = pd.Timestamp.now(tz='UTC') + pd.Timedelta(hours=2)
            temp_df['closed_date_filled'] = temp_df['closed_date'].fillna(current_time)

            temp_df['open_days'] = (
                                           temp_df['closed_date_filled'] - temp_df['create_date']
                                   ).dt.total_seconds() / 86400  # Convert to days

            features['open_days'] = temp_df.groupby('party_key')['open_days'].mean()
            features['max_open_days'] = temp_df.groupby('party_key')['open_days'].max()

        # Days since last alert
        if 'alert_date' in temp_df.columns:
            current_time = pd.Timestamp.now(tz='UTC')
            temp_df['days_since_alert'] = (current_time - temp_df['alert_date']
                                          ).dt.total_seconds() / 86400

            features['days_since_last_alert'] = temp_df.groupby('party_key')['days_since_alert'].min()
            features['avg_days_between_alerts'] = temp_df.groupby('party_key')['days_since_alert'].mean()

        if not features:
            return pd.DataFrame()

        result_df = pd.DataFrame(features).reset_index()
        return result_df

    def _generate_aggregation_features(self) -> pd.DataFrame:
        """Generate aggregated features from alert data."""
        features = {}

        # Extract prior alerts count
        if 'p46' in self.df.columns:
            temp_df = self.df.copy()
            temp_df['prior_alerts'] = temp_df['p46'].str.extract(r'(\d+)', expand=False)
            temp_df['prior_alerts'] = pd.to_numeric(temp_df['prior_alerts'], errors='coerce')
            features['prior_alerts'] = temp_df.groupby('party_key')['prior_alerts'].max()

        # Extract alert accounts count
        if 'p48' in self.df.columns:
            temp_df = self.df.copy()
            temp_df['alert_accounts'] = temp_df['p48'].str.extract(r'(\d+)', expand=False)
            temp_df['alert_accounts'] = pd.to_numeric(temp_df['alert_accounts'], errors='coerce')
            features['alert_accounts'] = temp_df.groupby('party_key')['alert_accounts'].max()

        # Count total alerts per party
        features['total_alerts'] = self.df.groupby('party_key').size()

        # Count unique alert types
        if 'alert_type_id' in self.df.columns:
            features['unique_alert_types'] = self.df.groupby('party_key')['alert_type_id'].nunique()

        if not features:
            return pd.DataFrame()

        return pd.DataFrame(features).reset_index()

    def _generate_risk_features(self) -> pd.DataFrame:
        """Generate risk categorization features."""
        if 'score' not in self.df.columns:
            return pd.DataFrame()

        temp_df = self.df[['party_key', 'score']].copy()
        temp_df['score'] = pd.to_numeric(temp_df['score'], errors='coerce')

        # Get max score per party
        max_scores = temp_df.groupby('party_key')['score'].max().reset_index()
        max_scores.rename(columns={'score': 'max_alert_score'}, inplace=True)

        # Calculate risk categories based on quartiles
        if len(max_scores) > 3:  # Need at least 4 values for quartiles
            quartiles = max_scores['max_alert_score'].quantile([0.25, 0.5, 0.75])

            conditions = [
                max_scores['max_alert_score'] <= quartiles[0.25],
                max_scores['max_alert_score'] <= quartiles[0.50],
                max_scores['max_alert_score'] <= quartiles[0.75],
                max_scores['max_alert_score'] > quartiles[0.75]
            ]

            max_scores['alert_risk_category'] = np.select(
                conditions,
                ['Low', 'Medium', 'High', 'Very High'],
                default='Unknown'
            )
        else:
            max_scores['alert_risk_category'] = 'Unknown'

        # Add average score
        avg_scores = temp_df.groupby('party_key')['score'].mean().reset_index()
        avg_scores.rename(columns={'score': 'avg_alert_score'}, inplace=True)

        result = max_scores.merge(avg_scores, on='party_key', how='left')

        return result

    def _generate_customer_features(self) -> pd.DataFrame:
        """Generate customer categorization features."""
        if 'p37' not in self.df.columns or 'p42' not in self.df.columns:
            return pd.DataFrame()

        temp_df = self.df[['party_key', 'p37', 'p42']].copy()

        # Clean and standardize values
        for col in ['p37', 'p42']:
            temp_df[col] = temp_df[col].str.strip().str.lower()

        # Create customer categorization
        temp_df['p42'] = temp_df['p42'].replace({
            'commrcl/business': 'comm/buss',
            'commercial/business': 'comm/buss',
            'commercial': 'comm/buss',
            'business': 'comm/buss'
        }, regex=False)

        temp_df['p37'] = temp_df['p37'].str.replace(' za', '', regex=False)

        temp_df['customer_categorization'] = (
                temp_df['p37'].str.capitalize() + ' ' +
                temp_df['p42'].str.capitalize()
        )

        temp_df['customer_categorization'] = temp_df['customer_categorization'].fillna('Undefined')

        # Get the most recent categorization per party
        result = temp_df.groupby('party_key')['customer_categorization'].last().reset_index()

        return result