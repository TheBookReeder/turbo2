"""preprocessing.py: contains multiple functions to allow for easy data
preprocessing"""
__author__ = "Mbongeni Mlotha"

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek, SMOTEENN
from imblearn.under_sampling import RandomUnderSampler
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class Preprocessing:
    """
    A utility class for preprocessing pandas DataFrames
    for machine learning workflows. Includes methods for 
    encoding, scaling, sampling, imputing, and more.
    """

    @staticmethod
    def data_split(X, y, train_size=0.80, test_val_size=0.5):
        """
        Split data into train, validation, and test sets.
        """
        try:
            # Initial split into train and remaining
            X_train, X_rem, y_train, y_rem = train_test_split(X, y, test_size=1 - train_size, random_state=42)
            # Split remaining into validation and test
            X_valid, X_test, y_valid, y_test = train_test_split(X_rem, y_rem, test_size=test_val_size, random_state=42)
            logger.info("Data split completed.")
            return X_train, X_valid, X_test, y_train, y_valid, y_test
        except Exception as e:
            logger.error(f"Error in data_split: {e}")
            return None, None, None, None, None, None

    @staticmethod
    def oversampler(X_train, y_train):
        """
        Apply SMOTE oversampling to the training set to handle class imbalance.
        """
        try:
            oversample = SMOTE()
            X_train_os, y_train_os = oversample.fit_resample(X_train, y_train)
            logger.info("SMOTE oversampling completed.")
            return X_train_os, y_train_os
        except Exception as e:
            logger.error(f"Error in oversampler: {e}")
            return X_train, y_train

    @staticmethod
    def oversam_smoteenn(X_train, y_train):
        """
        Apply SMOTEENN (combine SMOTE with ENN cleaning).
        """
        try:
            smote = SMOTEENN(random_state=42)
            return smote.fit_resample(X_train, y_train)
        except Exception as e:
            logger.error(f"Error in SMOTEENN: {e}")
            return X_train, y_train

    @staticmethod
    def undersampler(X_train, y_train):
        """
        Apply RandomUnderSampler to reduce majority class.
        """
        try:
            rus = RandomUnderSampler(random_state=42)
            return rus.fit_resample(X_train, y_train)
        except Exception as e:
            logger.error(f"Error in undersampler: {e}")
            return X_train, y_train

    @staticmethod
    def smotetomek(X_train, y_train):
        """
        Apply SMOTETomek for combined over/under-sampling and cleaning.
        """
        try:
            smk = SMOTETomek()
            return smk.fit_resample(X_train, y_train)
        except Exception as e:
            logger.error(f"Error in SMOTETomek: {e}")
            return X_train, y_train

    @staticmethod
    def dummy_var(cat_col):
        """
        Generate dummy variables from a single categorical column.
        """
        try:
            cat_col = pd.Series(cat_col)
            dummy_cols = pd.get_dummies(cat_col.astype(str), drop_first=True)
            dummy_cols.columns = [f'{cat_col.name}_{col}' for col in dummy_cols.columns]
            logger.info(f"Dummy variables created for {cat_col.name}")
            return dummy_cols
        except Exception as e:
            logger.error(f"Error in dummy_var: {e}")
            return pd.DataFrame()
            
    @staticmethod
    def align_and_encode_with_ohe(df, ohe):
        try:
            expected_cat_cols = ohe.feature_names_in_.tolist()
            for col in expected_cat_cols:
                if col not in df.columns:
                    logger.warning(f"Missing categorical column in inference: {col}. Filling with 'missing'.")
                    df[col] = 'missing'
            df[expected_cat_cols] = df[expected_cat_cols].fillna('missing')
            encoded = ohe.transform(df[expected_cat_cols]).toarray()
            encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(), index=df.index)
            logger.info("Categorical features aligned and encoded with trained OneHotEncoder.")
            return encoded_df
        except Exception as e:
            logger.error(f"Error in align_and_encode_with_ohe: {e}")
            return pd.DataFrame()
            
    @staticmethod
    def one_hot_encode(df, cols_to_encode):
        """
        One-hot encode a list of columns and join back to the dataframe.
        """
        try:
            for col in cols_to_encode:
                one_hot = pd.get_dummies(df[col], dtype=int)
                one_hot.columns = [col + '_' + str(val) for val in one_hot.columns]
                df = df.drop(col, axis=1)
                df = df.join(one_hot)
            logger.info(f"One-hot encoding completed for columns: {cols_to_encode}")
            return df
        except Exception as e:
            logger.error(f"Error in one_hot_encode: {e}")
            return df

    @staticmethod
    def one_hot_encoder(df, cat_cols):
        """
        Returns the encoded DataFrame and fitted OneHotEncoder object.
        """
        try:
            df_cat = df[cat_cols].copy()
            ohe = OneHotEncoder(handle_unknown='ignore')
            array_ohe = ohe.fit_transform(df_cat).toarray()
            ohe_df = pd.DataFrame(array_ohe, index=df_cat.index)
            ohe_df.columns = ohe.get_feature_names_out(cat_cols)
            logger.info(f"One-hot encoder applied to columns: {cat_cols}")
            return ohe, ohe_df
        except Exception as e:
            logger.error(f"Error in one_hot_encoder: {e}")
            return None, pd.DataFrame()

    @staticmethod
    def the_scaler(X):
        """
        Standardize features using StandardScaler.
        """
        try:
            scale = StandardScaler()
            X_scaled = scale.fit_transform(X)
            X_scaled_df = pd.DataFrame(X_scaled, index=X.index, columns=X.columns)
            logger.info("StandardScaler scaling completed.")
            return X_scaled_df, scale
        except Exception as e:
            logger.error(f"Error in the_scaler: {e}")
            return X, None

    @staticmethod
    def normalizer(X_train, X_test):
        """
        Normalize features to range 0–1 using MinMaxScaler.
        """
        try:
            numerical_cols = X_train.select_dtypes(np.number).columns
            norm = MinMaxScaler().fit(X_train[numerical_cols])
            X_train_norm = norm.transform(X_train[numerical_cols])
            X_test_norm = norm.transform(X_test[numerical_cols])
            logger.info("MinMaxScaler normalization completed.")
            return X_train_norm, X_test_norm
        except Exception as e:
            logger.error(f"Error in normalizer: {e}")
            return X_train, X_test

    @staticmethod
    def drop_highly_correlated(df, threshold=0.98):
        """
        Drops columns that are highly correlated above a threshold.
        """
        try:
            corr = df.drop('status_id', axis=1, errors='ignore').corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
            df.drop(columns=to_drop, axis=1, inplace=True)
            logger.info(f"Dropped highly correlated columns: {to_drop}")
            return df
        except Exception as e:
            logger.error(f"Error in drop_highly_correlated: {e}")
            return df

    @staticmethod
    def merge_large_dfs(df1_csv, df2_csv, key1, key2='False', merge_how='left', chunk_size=1000000):
        """
        Efficiently merge two large CSV files using chunked processing.
        """
        try:
            merged_df = pd.DataFrame()
            df1_iterator = pd.read_csv(df1_csv, chunksize=chunk_size, index_col=0)

            for chunk_df1 in df1_iterator:
                df2_iterator = pd.read_csv(df2_csv, chunksize=chunk_size, index_col=0)
                for chunk_df2 in df2_iterator:
                    if key2 != 'False':
                        merged_chunk = pd.merge(chunk_df1, chunk_df2, left_on=key1, right_on=key2, how=merge_how)
                    else:
                        merged_chunk = pd.merge(chunk_df1, chunk_df2, on=key1, how=merge_how)
                    merged_df = pd.concat([merged_df, merged_chunk], ignore_index=True)

            logger.info("Large DataFrames merged successfully.")
            return merged_df
        except Exception as e:
            logger.error(f"Error in merge_large_dfs: {e}")
            return pd.DataFrame()

    @staticmethod
    def column_summary(df):
        """
        Analyzes columns to classify them into binary, numeric, positive, and negative types.
        """
        try:
            null_cols = list(df[df.isnull()].columns)
            binary_cols = [col for col in df.columns if np.isin(df[col].dropna().unique(), [0, 1]).all()]
            numerical_cols = [col for col in df.columns if col not in df.select_dtypes('object').columns and col not in binary_cols]
            negative_cols = list(df[numerical_cols].columns[(df[numerical_cols] < 0).any()])
            positive_cols = list(df[numerical_cols].columns[(df[numerical_cols] >= 0).any()])
            return binary_cols, numerical_cols, negative_cols, positive_cols
        except Exception as e:
            logger.error(f"Error in column_summary: {e}")
            return [], [], [], []
            
    @staticmethod
    def remove_specific_columns(df, target_col):
        """
        Removes columns from the DataFrame that contain 'date', 'key', or 'id' in their names.
        Parameters:
            df (pd.DataFrame): The input DataFrame.
        Returns:
            pd.DataFrame: DataFrame with specified columns removed.
        """
        try:
            # Define the list of substrings to check for in the column names
            substrings_to_remove = ['_date', '_key', '_id', '_identifier', '_sk', 'p49']
            # Filter out the columns containing any of the substrings
            columns_to_keep = [col for col in df.columns if not any(sub in col.lower() for sub in substrings_to_remove) or col ==target_col]
            df_filtered = df[columns_to_keep]
            return df_filtered
        except Exception as e:
            logger.error(f"Error in remove_specific_columns: {e}")
        
     
    @staticmethod
    def custom_imputer(df):
        """
        Applies tailored missing value imputation for different column types.
        """
        try:
            binary_cols, numerical_cols, negative_cols, positive_cols = Preprocessing.column_summary(df)

            # Fill categorical string columns with '-1'
            for col in df.select_dtypes('object').columns:
                df[col] = df[col].fillna('-1')
                df[col] = df[col].astype(str)

            # Fill missing negative values
            for col in negative_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df[col] = df[col].fillna(1 if col not in positive_cols else -999999)
                df[col] = df[col].astype(float)

            # Fill missing positive-only values
            for col in positive_cols:
                if col not in negative_cols:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                    df[col] = df[col].fillna(-1)
                    df[col] = df[col].astype(float)

            # Fill binary column NaNs with -1
            for col in binary_cols:
                df[col] = df[col].fillna(-1)
                df[col] = df[col].astype(int)

            logger.info("Custom imputation completed.")
            return df
        except Exception as e:
            logger.error(f"Error in custom_imputer: {e}")
            return df
