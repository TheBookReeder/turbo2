__author__ = "Mbongeni Mlotha & Matthews Malatji"

import pandas as pd
import numpy as np
import re
import datetime
from functools import reduce
import importlib.util
import sys
import xml.etree.ElementTree as ET
from dateutil.relativedelta import relativedelta
import logging


# Configure logger
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AlertsFeatureGen:
    """
    This class is used to generate the alerts features.
    """
    def __init__(self, df):
        """
        Setup initial variables
        """
        try:
            self.df = df[['html_file_key', 'alert_date',
                          'alert_type_id', 'status_id',
                          'closed_date', 'create_date',
                          'score', 'alert_id', 'p33',
                          'p37', 'p42', 'p46', 'p48', 'p49']].copy()

            if 'p33' in df.columns:
                self.df.rename(columns={'p33': 'party_key'}, inplace=True)
                
            # Make sure we have the correct party keys: ZA region
            self.df.dropna(subset=['party_key'], inplace=True)
            self.df = self.df[self.df['party_key'].str.contains('ZA')]
            # Getting alerts with the status id's we are interested in
            self.df = self.df[self.df['status_id'].isin([7.0, 9.0])]
        except Exception as e:
            logger.error(f"Error during AlertsFeatureGen initialization: {e}")
            self.df = pd.DataFrame()
            
    #Recursively flattens an XML tree into a dictionary of element paths and text values.
    def parse_xml(self, element, parsed_data, path=""):
        new_path = f"{path}/{element.tag}"
        if element.text and element.text.strip():
            parsed_data[new_path] = element.text.strip()
        for child in element:
            self.parse_xml(child, parsed_data, new_path)
            
    #Parses and preprocesses XML alert data into a structured and merged dataframe. 
    def alert_preprocessing(self):
        key_columns = ['customer_id', 'alert_score', 'detection_trans_types']
        try:
            alert_data = self.df['html_file_key'].copy()

            if alert_data.empty:
                return self.df

            parsed_df = pd.DataFrame()

            for i, data in alert_data.items():
                if not data or not data.strip():
                    continue
                try:
                    root = ET.fromstring(data)
                    parsed_alert_data = {}
                    self.parse_xml(root, parsed_alert_data)

                    filtered_data = {key.split('/')[-1]: value
                                     for key, value in parsed_alert_data.items()
                                     if key.split('/')[-1] in key_columns}

                    if filtered_data:
                        temp_df = pd.DataFrame(filtered_data, index=[i])
                        parsed_df = pd.concat([parsed_df, temp_df], ignore_index=False)
                except ET.ParseError as e:
                    logger.warning(f"XML Parse Error at index {i}: {e}")
                    continue

            if parsed_df.empty:
                return self.df

            parsed_df = parsed_df.drop_duplicates()
            parsed_df.rename(columns={'customer_id': 'party_key'}, inplace=True)

            self.df = self.df.drop_duplicates()

            merged_df = self.df[['party_key']].merge(parsed_df, on='party_key', how='left')
            merged_df = merged_df.loc[:, ~merged_df.columns.duplicated()]
            return merged_df
        except Exception as e:
            logger.error(f"Error in alert_preprocessing: {e}")
            return pd.DataFrame()
            
    #Counts the number of transaction types per party from a delimited string column
    def count_trans_types(self, df):
        try:
            temp_df = df.copy()
            temp_df['no_transaction_types'] = temp_df['detection_trans_types'].apply(
                lambda x: 0 if x == 0 else len(x.split(',')) if pd.notna(x) else pd.NA)
            temp_df = temp_df.groupby('party_key')['no_transaction_types'].max().reset_index()
            temp_df['no_transaction_types'] = temp_df['no_transaction_types'].astype('Int64')
            return temp_df[['party_key', 'no_transaction_types']]
        except Exception as e:
            logger.error(f"Error in count_trans_types: {e}")
            return pd.DataFrame()
            
    #Aggregates maximum prior alert and alert account counts per party
    def agg_features(self):
        try:
            temp_df = self.df[['party_key', 'p46', 'p48']].copy()
            temp_df['prior_alerts'] = temp_df['p46'].str.extract('(\d+)').astype('Int64')
            temp_df['alert_accounts'] = temp_df['p48'].str.extract('(\d+)').astype('Int64')

            temp_df = temp_df.groupby('party_key').agg({'prior_alerts': 'max',
                                                        'alert_accounts': 'max'}).reset_index()
            return temp_df
        except Exception as e:
            logger.error(f"Error in agg_features: {e}")
            return pd.DataFrame()
            
    #Calculates how long an alert has been open in days between create and close dates. when close date is null, we use today's date 
    def alert_open_days(self):
        try:
            temp_df = self.df.copy()

            null_count = temp_df["closed_date"].isnull().sum()
            if null_count > 0:
                logger.info(f"{null_count} null 'closed_date' values found and imputed with current time + 2 hours.")
            else:
                logger.info("No null 'closed_date' values found. No imputation needed.")

            temp_df['create_date'] = pd.to_datetime(temp_df['create_date'], errors='coerce', utc=True)
            temp_df["closed_date"] = pd.to_datetime(temp_df['closed_date'], errors='coerce', utc=True)  

            impute_ts = pd.Timestamp.now(tz='UTC') + pd.Timedelta(hours=2)
            temp_df["closed_date"] = temp_df['closed_date'].fillna(impute_ts)
            
            logger.info(f"Created date unique values: {temp_df['create_date'].unique()}")
            logger.info(f"Closed date unique values: {temp_df['closed_date'].unique()}")

            temp_df['open_days'] = (temp_df['closed_date'] - temp_df['create_date']).dt.days
            open_days_df = temp_df.groupby(['party_key', 'alert_id'])['open_days'].last().reset_index()
            return open_days_df
        except Exception as e:
            logger.error(f"Error in alert_open_days: {e}")
            return pd.DataFrame()
            
    #Extracts and aggregates the maximum number of prior alerts per party
    def prior_alerts(self):
        try:
            temp_df = self.df[['party_key', 'p46']].copy()
            temp_df['prior_alerts'] = temp_df['p46'].str.extract('(\d+)').astype('Int64')
            return temp_df.groupby('party_key')['prior_alerts'].max().reset_index()
        except Exception as e:
            logger.error(f"Error in prior_alerts: {e}")
            return pd.DataFrame()
            
    #Extracts and aggregates the maximum number of alert accounts per party
    def alert_accounts(self):
        try:
            temp_df = self.df[['party_key', 'p48']].copy()
            temp_df['alert_accounts'] = temp_df['p48'].str.extract('(\d+)').astype('Int64')
            return temp_df.groupby('party_key')['alert_accounts'].max().reset_index()
        except Exception as e:
            logger.error(f"Error in alert_accounts: {e}")
            return pd.DataFrame()
            
   #Categorizes alert scores into risk levels using quartile thresholds
    def categorize_alert(self, df):
        try:
            temp_df = df[['party_key', 'alert_score']].copy()
            temp_df['alert_score'] = pd.to_numeric(temp_df['alert_score'], errors='coerce')
            temp_df = temp_df.groupby('party_key')['alert_score'].max().reset_index()

            quartiles = temp_df['alert_score'].quantile([0.25, 0.5, 0.75])
            low_score, medium_score, high_score = quartiles

            temp_df['alert_risk_category'] = np.where(temp_df['alert_score'] <= low_score, "Low",
                                                      np.where(temp_df['alert_score'] <= medium_score, "Medium",
                                                               np.where(temp_df['alert_score'] <= high_score, "High",
                                                                        "Very High")))
            return temp_df[['party_key', 'alert_score', 'alert_risk_category']]
        except Exception as e:
            logger.error(f"Error in categorize_alert: {e}")
            return pd.DataFrame()
            
    #Categorizes customers based on combined and cleaned values of P37 and P42.
    def categorize_customer(self):
        try:
            temp_df = self.df[['party_key', 'p37', 'p42']].copy()
            temp_df['p42'] = temp_df['p42'].str.strip().str.lower()
            temp_df['p37'] = temp_df['p37'].str.strip().str.lower()
            temp_df['p42'].replace('commrcl/business', 'Comm/Buss', regex=True, inplace=True)
            temp_df['p37'].replace(' za', '', regex=True, inplace=True)

            temp_df['customer_categorization'] = temp_df['p37'].str.capitalize() + ' ' + temp_df['p42'].str.capitalize()
            temp_df['customer_categorization'] = temp_df['customer_categorization'].fillna('Undefined')
            return temp_df[['party_key', 'customer_categorization']]
        except Exception as e:
            logger.error(f"Error in categorize_customer: {e}")
            return pd.DataFrame()
            
    #Runs preprocessing and generates transaction counts and risk categories from alert data.
    def process_alerts(self):
        try:
            process_df = self.alert_preprocessing()
            txns_df = self.count_trans_types(process_df)
            alert_risk_df = self.categorize_alert(process_df)
            return txns_df, alert_risk_df
        except Exception as e:
            logger.error(f"Error in process_alerts: {e}")
            return pd.DataFrame(), pd.DataFrame()
            
    #Generates the final merged alert feature set by combining all alert-related features
    def generate(self):
        try:
            logger.info("Starting alert feature generation...")

            categorize_customer_df = self.categorize_customer()
            open_days_df = self.alert_open_days()
            agg_df = self.agg_features()
            txns_df, alert_risk_df = self.process_alerts()

            alert_df_list = [open_days_df, agg_df, categorize_customer_df, txns_df, alert_risk_df]

            final_alerts_df = reduce(lambda left, right: pd.merge(left, right, on='party_key', how='outer'),
                                     alert_df_list)
            final_alerts_df.drop_duplicates(inplace=True)

            self.df['alert_date'] = pd.to_datetime(self.df['alert_date'], errors='coerce')
            alerts_df = self.df[['status_id', 'party_key', 'alert_date', 'p49']].sort_values(
                by='alert_date', ascending=False)

            alerts_df = alerts_df.groupby(['party_key', 'status_id']).agg({'alert_date': 'max', 'p49': 'last'}).reset_index()
            alerts_df.drop_duplicates(inplace=True)

            final_alerts_df = alerts_df.merge(final_alerts_df, on='party_key', how='left')
            final_alerts_df.drop_duplicates(inplace=True)

            logger.info("Alert feature generation completed.")
            return final_alerts_df
        except Exception as e:
            logger.error(f"Error in generate: {e}")
            return pd.DataFrame()



        