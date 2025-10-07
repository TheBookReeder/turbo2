__author__ = "Mbongeni Mlotha & Risuna Nkolele"
import numpy as np
import pandas as pd
import datetime as dt
import itertools
import logging

# Configure logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AccPartyFeatureGen:
    """
    This class generates account and party-related features from a DataFrame.
    """
    def __init__(self, df):
        """
        Initialize the feature generator with a DataFrame.
        """
        self.df = df
        self.logger = logger

    #Calculate the number of unique accounts per party.
    def num_accounts(self):
        try:
            temp_df = self.df.copy()
            num_accs = temp_df.groupby('party_key')[['account_key']].nunique()
            num_accs.columns = ["unique_account_key"]
            num_accs.reset_index(inplace=True)
            return num_accs["unique_account_key"]
        except Exception as e:
            self.logger.error(f"Error in num_accounts: {e}")
            return pd.Series()

    #Extract binary flag columns (0/1) from the dataset, excluding 'sk' columns.
    def flag_cols(self):
        try:
            temp_df = self.df.copy()
            # Identify columns with only 0s and 1s
            flag_cols = [col for col in temp_df.columns if any(temp_df[col].isin([0, 1]))]
            flag_cols = list(set(flag_cols))
            flags_df = temp_df[['party_key', 'account_key'] + flag_cols].copy()
            # Drop secondary key columns
            sk_columns = [col for col in flags_df.columns if 'sk' in col]
            flags_df.drop(sk_columns, axis=1, inplace=True)
            return flags_df
        except Exception as e:
            self.logger.error(f"Error in flag_cols: {e}")
            return pd.DataFrame()

    # Calculate the total account value for each party.
    def total_acc_value(self):
        try:
            temp_df = self.df.copy()
            temp_df = temp_df.groupby('party_key')[['acct_curr_st_account_value']].sum()
            temp_df.columns = ["total_account_value"]
            temp_df.reset_index(inplace=True)
            return temp_df
        except Exception as e:
            self.logger.error(f"Error in total_acc_value: {e}")
            return pd.DataFrame()

    #Count the number of unique account products per party.
    def num_unique_products(self):
        try:
            temp_df = self.df.copy()
            num_prod = temp_df.groupby('party_key')[['account_product_sk']].nunique()
            num_prod.columns = ["unique_account_product"]
            num_prod.reset_index(inplace=True)
            return num_prod["unique_account_product"]
        except Exception as e:
            self.logger.error(f"Error in num_unique_products: {e}")
            return pd.Series()

    # Derive account classification (e.g., CA, CC) and value category (e.g., High, Low).
    def acc_class(self):
        try:
            temp_df = self.df.copy()
            # Extract classification (before '(') and value (inside parentheses)
            temp_df['acc_classification'] = [
                string.split('(', 1)[0].strip() if not isinstance(string, float) else string
                for string in self.df['account_classification_desc']
            ]
            temp_df['acc_value_desc'] = [
                string.split('(', 1)[1].split(')')[0] if not isinstance(string, float) else string
                for string in self.df['account_classification_desc']
            ]

            # Pivot by classification type
            class_desc_df = temp_df.pivot_table(values='account_key', index='party_key',
                                                columns='acc_classification',
                                                aggfunc=lambda x: x.nunique()).reset_index()
            # Pivot by value description
            class_value_df = temp_df.pivot_table(values='account_key', index='party_key',
                                                 columns='acc_value_desc',
                                                 aggfunc=lambda x: x.nunique()).reset_index()

            # Merge both
            class_df = class_desc_df.merge(class_value_df, how='outer', on='party_key')
            return class_df
        except Exception as e:
            self.logger.error(f"Error in acc_class: {e}")
            return pd.DataFrame()

    #Month difference
    def diff_month(d1, d2):
            return (d1.year - d2.year) * 12 + d1.month - d2.month

    # Calculate how long a party has been active in months.
    def party_duration(self):
        try:
            temp_df = self.df.copy()
            temp_df['party_effective_date'] = pd.to_datetime(temp_df['party_effective_date'], errors='coerce')

            if 'party_effective_date' not in temp_df.columns:
                self.logger.warning('Column "party_effective_date" not found.')
                return pd.DataFrame()

            # Calculate tenure where party is active
            temp_df['party_tenure'] = temp_df.apply(
                lambda x: diff_month(dt.datetime.today(), x['party_effective_date'])
                if pd.notnull(x['party_effective_date']) and x.get('party_is_active', 0) == 1
                else np.nan, axis=1)

            return temp_df[['party_key', 'account_key', 'party_tenure']]
        except Exception as e:
            self.logger.error(f"Error in party_duration: {e}")
            return pd.DataFrame()

    #Calculate how long an account has been open in months.
    def acc_tenure(self):
        try:
            temp_df = self.df.copy()
            temp_df[['acc_expiration_date', 'acc_effective_date']] = temp_df[
                ['acc_expiration_date', 'acc_effective_date']].apply(pd.to_datetime, errors='coerce')

            # Check required columns
            if 'acc_expiration_date' not in temp_df.columns or 'acc_effective_date' not in temp_df.columns:
                self.logger.warning('Effective/Expiration date columns are missing.')
                return pd.DataFrame()

            # Calculate duration
            temp_df['acc_duration'] = temp_df.apply(
                lambda x: diff_month(x['acc_expiration_date'], x['acc_effective_date'])
                if pd.notnull(x['acc_expiration_date']) and pd.notnull(x['acc_effective_date'])
                else diff_month(dt.datetime.today(), x['acc_effective_date']), axis=1)

            return temp_df[['party_key', 'account_key', 'acc_duration']]
        except Exception as e:
            self.logger.error(f"Error in acc_tenure: {e}")
            return pd.DataFrame()

    #Determine if a party has one or more dependents.
    def has_dependents(self):
        try:
            temp_df = self.df.copy()
            temp_df['has_dependents'] = np.where(temp_df['number_of_dependents'] >= 1, 1, 0)
            return temp_df['has_dependents']
        except Exception as e:
            self.logger.error(f"Error in has_dependents: {e}")
            return pd.Series()

    #Parse account_classification_desc into classification_type and account_value.
    def acc_desc_feat(self):
        try:
            temp_df = self.df[['account_classification_desc']].copy()

            temp_df['classification_type'] = [
                string.split('(', 1)[0].strip() if string else string
                for string in self.df['account_classification_desc']
            ]
            temp_df['account_value'] = [
                string.split('(', 1)[1].split(')')[0] if string else string
                for string in self.df['account_classification_desc']
            ]
            temp_df['account_value'] = [
                string.split(' ')[0] if string and 'value' in string else string
                for string in temp_df['account_value']
            ]

            return temp_df[['classification_type', 'account_value']]
        except Exception as e:
            self.logger.error(f"Error in acc_desc_feat: {e}")
            return pd.DataFrame()

    # Clean and categorize account_type_desc column.
    def cat_acc_type(self):
        try:
            temp_df = self.df.copy()
            temp_df['account_type_desc'] = temp_df['account_type_desc'].str.lower().str.strip()
            # Words to remove from descriptions
            remove_words = ['small', 'medium', 'large', 'wealth', 'private banking', 'unclassified',
                            'mass market', 'affluent / elite', 'low income']
            pattern = '|'.join(remove_words)

            temp_df['account_type_category'] = temp_df['account_type_desc'].replace(pattern, '', regex=True).str.strip()
            return temp_df['account_type_category']
        except Exception as e:
            self.logger.error(f"Error in cat_acc_type: {e}")
            return pd.Series()

    #Run all feature generation functions and return enriched DataFrame.
    def generate(self):
        self.logger.info("Generating features...")
        try:
            acc_party_df = self.flag_cols()
            acc_party_df[['classification_type', 'account_value']] = self.acc_desc_feat()
            acc_party_df['account_type_category'] = self.cat_acc_type()
            acc_party_df['unique_accounts'] = self.num_accounts()
            acc_party_df['acc_key'] = [acc[3:] if isinstance(acc, str) and len(acc) > 3 else acc for acc in acc_party_df['account_key']]
            acc_party_df['unique_products'] = self.num_unique_products()
            acc_party_df['has_dependents'] = self.has_dependents()

            acc_class_df = self.acc_class()
            acc_party_df = acc_party_df.merge(acc_class_df, how='outer', on='party_key')

            party_tenure_df = self.party_duration()
            acc_party_df = acc_party_df.merge(party_tenure_df, how='outer', on=['party_key', 'account_key'])
            self.logger.info("Feature generation complete.")
            return acc_party_df

        except Exception as e:
            self.logger.error(f"Error in generate: {e}")
            return pd.DataFrame()
        

        
        
    