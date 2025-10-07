"""cleaner.py: contains multiple functions to allow for easy cleaning of Pandas
DataFrames"""
__author__ = "Sasha Naidoo & Mbongeni Mlotha"
import pandas as pd
import numpy as np
import itertools
import logging

# Configure logger
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Clean:
    """
    This class can be used to clean pandas DataFrames in preparation for any
    Data Science or modeling.
    """

    def __init__(self):
        self.logger = logger
        self.logger.info('[init] Clean initialised')

    # Cleans multiple DataFrames by removing duplicates, dropping columns with
    # excessive missing values, and coerce any column that is numeric in any DF
    # to numeric across all DFs
    def cleaner(self, df_dict, threshold):
        try:
            self.logger.info('Cleaning Data...')
            numerical_cols = []

            for df_name, df in df_dict.items():
                # Drop duplicates
                df = df.drop_duplicates(keep='first').reset_index(drop=True)

                # Get missing column names with missing data above a threshold
                missing_cols = self.top_missing_cols(df, threshold)['Columns']
                # Drop those columns
                df = df.drop(columns=missing_cols, errors='ignore')

                # Get numerical columns and make sure they are numeric
                for column in df.select_dtypes(np.number).columns:
                    df[column] = pd.to_numeric(df[column], errors='coerce')

            return df_dict

        except Exception as e:
            self.logger.error(f"Error in cleaner: {e}")
            return df_dict
    
    # Returns columns from the DataFrame with missing value fractions above a
    # specified threshold
    def top_missing_cols(self, df, missing_threshold, cols_to_check=None):
        try:
            cols = cols_to_check if cols_to_check else df.columns
            missing_fraction = df[cols].isna().mean()
            return missing_fraction[
                missing_fraction >= missing_threshold].sort_values(
                ascending=False).to_frame(name='Missing Fraction')
        except Exception as e:
            self.logger.error(f"Error in top_missing_cols: {e}")
            return pd.DataFrame()

        
