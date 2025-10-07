__author__ = "Mbongeni Mlotha"
import pandas as pd
import numpy as np
import itertools
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RiskFeatureGen:
    """
    This class generates all the features for the risk data, including
    identifying risk level changes and splitting into account-level
    and party-level features.
    """

    def __init__(self, df):
        self.df = df
        self.logger = logger
        self.logger.info("Initialized RiskFeatureGen.")

    def risk_level_change(self):
        """
        Computes whether a risk level change occurred for each entity.

        Returns:
            DataFrame with columns: ['entity_key', 'risk_level_change']
        """
        try:
            temp_df = self.df[['entity_key', 'risk_level_code_cd', 'ref_entity_sk']].copy()

            # Pivot to count unique ref_entity_sk by risk_level_code_cd
            temp_df = temp_df.pivot_table(
                values='ref_entity_sk',
                index="entity_key",
                columns="risk_level_code_cd",
                aggfunc=lambda x: x.nunique()
            ).reset_index()

            # If more than one risk level has exactly one entry, it's a change
            sum_of_risk_values = np.sum(temp_df.iloc[:, 1:].values == 1, axis=1)
            temp_df['risk_level_change'] = np.where(sum_of_risk_values > 1, 1, 0)
            self.logger.info("Risk level change feature generated.")
            return temp_df[['entity_key', 'risk_level_change']]
        except Exception as e:
            self.logger.error(f"Error in risk_level_change: {e}")
            return pd.DataFrame(columns=['entity_key', 'risk_level_change'])

    #Generates and splits risk features into account-level and party-level.
    def generate(self):
        try:
            risk_df = self.risk_level_change()
            # Define account prefixes
            acc_prefixes = ['CA', 'CC', 'DS', 'LN', 'ND', 'SA']
            mask = risk_df['entity_key'].str.contains('|'.join(acc_prefixes), na=False)
            # Account-level
            risk_acc_df = risk_df[mask].copy()
            risk_acc_df.rename(columns={
                'entity_key': 'account_key',
                'risk_level_change': 'acc_risk_level_change'
            }, inplace=True)
            # Party-level
            risk_prty_df = risk_df[~mask].copy()
            risk_prty_df.rename(columns={
                'entity_key': 'party_key',
                'risk_level_change': 'prty_risk_level_change'
            }, inplace=True)

            self.logger.info("Risk features split into account and party level.")
            return {
                'risk': risk_df,
                'risk_acc': risk_acc_df.reset_index(drop=True),
                'risk_prty': risk_prty_df.reset_index(drop=True)
            }

        except Exception as e:
            self.logger.error(f"Error in generate: {e}")
            return {
                'risk': pd.DataFrame(),
                'risk_acc': pd.DataFrame(),
                'risk_prty': pd.DataFrame()
            }
