"""preprocessing.py: contains multiple functions to allow for easy data
preprocessing"""
__author__ = "Mbongeni Mlotha, Timothy Reeder"
import pandas as pd
import numpy as np
import logging
from config.config_loader import ConfigLoader
from src.pipeline.cleaner import Clean
from src.loan_feat import LoansFeatureGen
from src.alerts_feat import AlertsFeatureGen
from src.acc_party_feat import AccPartyFeatureGen
from src.risk_feat import RiskFeatureGen

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
config = ConfigLoader.load_config()

class Preprocessor:
    """
    This class runs everything from cleaning the data to feature generation to
    merging and assembling the final features. Then will prepare the data into
    a "model matrix". There is also a method on metadata extraction.
    """
    def __init__(self, artifacts, categorical_columns):
        self._ohe = artifacts.ohe
        self._expected_columns = artifacts.expected_columns
        self._columns_to_drop = artifacts.columns_to_drop
        self._categorical_columns = list(categorical_columns or [])

    # ---------- Cleaning ----------
    @staticmethod
    def clean(df_dict, threshold):
        """
        Cleans all dataframes in a DF dict
        """
        try:
            cleaner = Clean()
            cleaned = cleaner.cleaner(df_dict, threshold)
            logger.info("Data cleaned.")
            return cleaned
        except Exception:
            logger.exception("Error cleaning data.")
            raise

    # ---------- Feature generation ----------
    @staticmethod
    def generate_features(cleaned):
        """
        Creates all the features required for feature generation.
        """
        try:
            out = dict()
            out['alerts'] = AlertsFeatureGen(cleaned['alerts']).generate()
            if out['alerts'].empty:
                logger.warning("Generated 'alerts' features are empty.")

            out['acc_prty'] = AccPartyFeatureGen(cleaned['acc_prty']).generate()
            out['loans']    = LoansFeatureGen(cleaned['loans']).generate()

            risk_dict = RiskFeatureGen(cleaned['risk']).generate()
            out.update(risk_dict)

            logger.info("Feature generation complete.")
            return out
        except KeyError as e:
            logger.exception(f"Missing expected input for feature generation: {e}")
            raise
        except Exception:
            logger.exception("Feature generation failed.")
            raise

    # ---------- Merge / assemble final features ----------
    @staticmethod
    def assemble_features(feat):
        """
        Merges the feature dfs into a single wide DF ready for model prep.
        """
        try:
            # Merge account party with loan data
            if 'acc_prty' not in feat or 'loans' not in feat:
                logger.warning("Missing 'acc_prty' or 'loans' features. "
                               "Returning empty.")
                return pd.DataFrame()

            merged = feat['acc_prty'].merge(
                feat['loans'],
                left_on='acc_key',
                right_on='loan_key',
                how='left'
            )

            # One record per party_key
            if 'party_key' not in merged.columns:
                logger.warning("'party_key' not in merged data; returning empty.")
                return pd.DataFrame()
            merged = merged.groupby('party_key', as_index=False).first()

            # Risk joins (guard columns)
            if 'risk_acc' in feat and 'account_key' in feat['risk_acc'].columns:
                if 'account_key' in merged.columns:
                    merged = merged.merge(feat['risk_acc'], on='account_key', how='left')
                else:
                    logger.warning("'account_key' not found for merging risk_acc; skipping.")

            if 'risk_prty' in feat:
                merged = merged.merge(feat['risk_prty'], on='party_key', how='left')

            # Alerts join
            if 'alerts' not in feat:
                logger.warning("Missing 'alerts' features; returning merged without alerts.")
                final_df = merged
            else:
                final_df = feat['alerts'].merge(merged, on='party_key', how='left')

            final_df = final_df.drop_duplicates().reset_index(drop=True)
            logger.info(f"Final assembled features shape: {final_df.shape}")
            return final_df
        except Exception:
            logger.exception("Error assembling features.")
            raise

    # ---------- Prepare model matrix ----------
    def prepare_model_matrix(self, final_df, fill_missing = 0.0):
        """
        Applies column removal, OHE, column drops, and alignment to expected
        columns. Returns X_final ready for model scoring.
        """
        if final_df.empty:
            return final_df

        df = final_df.copy()

        # Remove domain-specific columns (delegates to your Preprocessing)
        try:
            df = Preprocessing.remove_specific_columns(df, target_col=None)
            logger.info(f"Removed specific columns: {df.shape}")
        except Exception as e:
            logger.warning(f"Failed to remove specific columns; proceeding. Reason: {e}")

        # Ensure all categorical columns exist
        cat_cols = [c for c in self._categorical_columns if c in df.columns]
        missing_cat = [c for c in self._categorical_columns if c not in df.columns]
        if missing_cat:
            for c in missing_cat:
                df[c] = pd.Series(index=df.index, dtype="object")
            logger.warning(f"Added missing categorical columns with empty values: {missing_cat}")

        # OHE (assumes fitted encoder)
        try:
            encoded = self._ohe.transform(df[cat_cols])
            ohe_feature_names = list(self._ohe.get_feature_names_out())
            ohe_df = pd.DataFrame(encoded, columns=ohe_feature_names, index=df.index)
        except Exception:
            logger.exception("Error applying OneHotEncoder.")
            raise

        # Drop original categorical columns and append encoded ones
        df = df.drop(columns=cat_cols, errors='ignore')
        df = pd.concat([df, ohe_df], axis=1)

        # Drop configured columns
        to_remove = [c for c in self._columns_to_drop if c in df.columns]
        if to_remove:
            df = df.drop(columns=to_remove, errors='ignore')
            logger.info(f"Dropped columns: {to_remove}")

        # Align to expected columns (fill with fill_missing, not NaN for model stability)
        missing_expected = [c for c in self._expected_columns if c not in df.columns]
        for c in missing_expected:
            df[c] = fill_missing
        df = df.reindex(columns=self._expected_columns, fill_value=fill_missing)

        logger.info(f"Model matrix aligned. Shape: {df.shape}")
        return df

    # ---------- Metadata extraction ----------
    @staticmethod
    def extract_metadata(df, meta_cols, rename_map):
        if df.empty:
            return pd.DataFrame(columns=[rename_map.get(c, c) for c in meta_cols])
        keep = [c for c in meta_cols if c in df.columns]
        meta = df.loc[:, keep].copy()
        meta.rename(columns=rename_map, inplace=True)
        return meta

    # Split data into train, validation, and test sets.
    @staticmethod
    def data_split(X, y, train_size=0.70, test_val_size=0.5):
        try:
            # Initial split into train and remaining
            X_train, X_rem, y_train, y_rem = train_test_split(X, y, test_size=1 - train_size, random_state=42)
            # Split remaining into validation and test
            X_valid, X_test, y_valid, y_test = train_test_split(X_rem, y_rem, test_size=test_val_size, random_state=42)
            logger.info("Data split completed.")
            return X_train, X_valid, X_test, y_train, y_valid, y_test
        except Exception as e:
            logger.error(f"Error in data_split: {e}")
            return X_train, X_valid, X_test, y_train, y_valid, y_test

    #Removes columns from the DataFrame that contain 'date', 'key', or 'id' in their names.
    @staticmethod
    def remove_specific_columns(df, target_col):
        try:
            # Define the list of substrings to check for in the column names
            substrings_to_remove = config[data_cleaning][substrings_to_remove]
            # Filter out the columns containing any of the substrings
            columns_to_keep = [col for col in df.columns if not any(sub in col.lower() for sub in substrings_to_remove) or col ==target_col]
            df_filtered = df[columns_to_keep]
            return df_filtered
        except Exception as e:
            logger.error(f"Error in remove_specific_columns: {e}")

