__author__ = "Mbongeni Mlotha & Wandisa Mfenguza"
import pandas as pd
import numpy as np
from dateutil.relativedelta import relativedelta
import datetime as dt
import logging

# Configure logger
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

class LoansFeatureGen:
    """
    A class to generate engineered features from loan data.
    """

    def __init__(self, df):
        """
        Initialize the LoansFeatureGen class.

        Args:
            df (pd.DataFrame): Input DataFrame containing loan data.
        """
        self.df = df
        self.logger = logger
        self.logger.info("Initialized LoansFeatureGen.")

    #Calculate the remaining loan term in months from current date to the anticipated settlement date.
    def remaining_term(self):
        try:
            temp_df = self.df[["loan_date", "anticipated_settlement_date"]].copy()
            temp_df["anticipated_settlement_date"] = pd.to_datetime(
                temp_df["anticipated_settlement_date"], errors="coerce"
            )

            temp_df["RemainingTerm"] = temp_df["anticipated_settlement_date"].apply(
                lambda x: (
                    (
                        relativedelta(x, dt.datetime.now()).months
                        + relativedelta(x, dt.datetime.now()).years * 12
                    )
                    if pd.notnull(x)
                    else np.nan
                )
            )

            return temp_df["RemainingTerm"]
        except Exception as e:
            self.logger.error(f"Error in remaining_term: {e}")
            return pd.Series()

    # Extract the loan description from the loan status description. 
    def loan_desc(self):
        try:
            temp_df = self.df.copy()
            temp_df["loan_desc"] = [
                (
                    str(status).split("-", 1)[0].strip()
                    if pd.notnull(status) and len(str(status)) != 0
                    else status
                )
                for status in temp_df["loan_status_desc"]
            ]
            return temp_df[["loan_key", "account_sk", "loan_desc"]]
        except Exception as e:
            self.logger.error(f"Error in loan_desc: {e}")
            return pd.DataFrame()

    # Extract the active/inactive status from the loan status description.
    def loan_active_status(self):
        try:
            temp_df = self.df.copy()
            temp_df["loan_active_status"] = [
                (
                    status.split("-", 1)[1].strip()
                    if pd.notnull(status) and len(str(status)) != 0
                    else status
                )
                for status in temp_df["loan_status_desc"]
            ]
            return temp_df["loan_active_status"]
        except Exception as e:
            self.logger.error(f"Error in loan_active_status: {e}")
            return pd.Series()

    #Flag loans that are in arrears based on delinquency status.
    def arrears(self):
        try:
            temp_df = self.df[["loan_key", "delinquency_status"]].copy()
            temp_df["delinquency_status"] = temp_df["delinquency_status"].str.strip()
            temp_df["arrears_flag"] = np.where(
                temp_df["delinquency_status"] == "IN ARREARS", 1, 0
            )
            return temp_df["arrears_flag"]
        except Exception as e:
            self.logger.error(f"Error in arrears: {e}")
            return pd.Series()

    #Identify loans settled early (i.e., zero balance with a future settlement date).
    def early_settlement_flag(self, df):
        try:
            temp_df = df[
                ["loan_key", "loan_bal_outstanding", "anticipated_settlement_date"]
            ].copy()
            temp_df["anticipated_settlement_date"] = pd.to_datetime(
                temp_df["anticipated_settlement_date"], errors="coerce"
            )
            prev_day_date = dt.datetime.now() - dt.timedelta(days=1)

            temp_df["is_early_settlement"] = (
                (temp_df["loan_bal_outstanding"] == 0)
                & (temp_df["anticipated_settlement_date"] > prev_day_date)
            ).astype(int)

            return temp_df["is_early_settlement"]
        except Exception as e:
            self.logger.error(f"Error in early_settlement_flag: {e}")
            return pd.Series()

    #Generate flags for loans with outstanding balances and early settlements.
    def outstanding_and_early_settlement(self):
        try:
            temp_df = self.df.copy()
            temp_df["loan_bal_outstanding"] = np.where(
                temp_df["outstanding_loan_balance"] > 0, 1, 0
            )
            temp_df["is_early_settlement"] = self.early_settlement_flag(temp_df)
            return temp_df[["loan_bal_outstanding", "is_early_settlement"]]
        except Exception as e:
            self.logger.error(f"Error in outstanding_and_early_settlement: {e}")
            return pd.DataFrame()
            
    #Generate a consolidated DataFrame of engineered loan features.
    def generate(self):
        try:
            self.logger.info("Generating loan features...")

            loan_df = self.loan_desc()
            loan_df["loan_active_status"] = self.loan_active_status()
            loan_df["loan_status"] = loan_df["loan_active_status"].map(
                {"Active": 1, "Inactive": 0}
            )
            loan_df["anticipated_rem_term"] = self.remaining_term()
            loan_df["arrears"] = self.arrears()

            out_df = self.outstanding_and_early_settlement()
            loan_df["loan_bal_outstanding"] = out_df["loan_bal_outstanding"]
            loan_df["is_early_settlement"] = out_df["is_early_settlement"]

            loan_feat_df = loan_df[
                [
                    "loan_key",
                    "account_sk",
                    "loan_desc",
                    "anticipated_rem_term",
                    "arrears",
                    "loan_status",
                    "loan_bal_outstanding",
                    "is_early_settlement",
                ]
            ].copy()

            loan_feat_df.drop_duplicates(inplace=True)
            loan_feat_df.reset_index(drop=True, inplace=True)

            self.logger.info("Loan feature generation complete.")
            return loan_feat_df
        except Exception as e:
            self.logger.error(f"Error in generate: {e}")
            return pd.DataFrame()
