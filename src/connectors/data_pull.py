__author__ = 'Risuna Nkolele, Timothy Reeder'

import logging
import pandas as pd
from config.config_loader import ConfigLoader
from utils.directory_manager import DirectoryManager

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PullData:
    """
    A class to handle data extraction from various sources such as Denodo
    or Parquet files.
    """

    def __init__(self, connector=None):
        self.df_dict = dict()
        self.connector = connector

        try:
            self.config = ConfigLoader.load_config()
            dirs = DirectoryManager()
            query_path = dirs.queries_path/config['data_queries']['filename']
            with open(query_path, "r") as f:
                queries = f.read().strip().split("\n\n")

            if len(queries) != 4:
                e_str = "Expected 4 queries separated by double newlines in queries.txt"
                raise ValueError(e_str)

            self.alerts_query, self.loans_query, self.acc_prty_query, self.risk_query = queries
            logger.info(f"Loaded queries successfully from {query_path}")

        except Exception as e:
            logger.error(f"Failed to load queries file: {e}")
            raise

        logger.info("Initialized PullData instance.")

    # Pulls data from a database in chunks to avoid memory overload.
    def pull_chunks(self, chunks, total_rows, sql_query, table_name, conn):
        df_list = []
        chunk_size = chunks
        total = total_rows
        logger.info(f"Starting to pull data from '{table_name}' in chunks.")

        offset = 0
        while offset < total:
            logger.info(f"Reading chunk starting at offset {offset}")
            query = sql_query.format(offset=offset, chunk_size=chunk_size)

            try:
                chunk_df = pd.read_sql(query, conn)
                logger.info(f"Successfully read chunk at offset {offset} with {len(chunk_df)} rows.")
            except Exception as e:
                logger.error(f"Error reading chunk at offset {offset}: {e}")
                break

            if chunk_df.empty:
                logger.warning(f"No data returned for chunk at offset {offset}. Stopping.")
                break

            df_list.append(chunk_df)
            offset += chunk_size

        logger.info(f"Finished pulling data from '{table_name}'. Total chunks: {len(df_list)}")
        return pd.concat(df_list, ignore_index=True) if df_list else pd.DataFrame()

    # Pulls data from Denodo using the provided connector and predefined SQL queries. 
    def denodo_pull(self):
        if not self.connector:
            logger.error("DenodoConnector is not initialized.")
            raise ValueError("DenodoConnector is not initialized.")

        logger.info("Connecting to Denodo...")
        cnxn = self.connector.get_connection()

        logger.info("Pulling datasets from Denodo...")
        batch_size = self.config['data_fetch']['batch_size']
        max_rows = self.config['data_fetch']['max_rows']
        self.df_dict['alerts'] = self.pull_chunks(batch_size, max_rows, self.alerts_query, 'alerts', cnxn)
        self.df_dict['acc_prty'] = self.pull_chunks(batch_size, max_rows, self.acc_prty_query, 'acc_prty', cnxn)
        self.df_dict['loans'] = self.pull_chunks(batch_size, max_rows, self.loans_query, 'loans', cnxn)
        self.df_dict['risk'] = self.pull_chunks(batch_size, max_rows, self.risk_query, 'risk', cnxn)
        cnxn.close()
        logger.info("Denodo connection closed.")
        return self.df_dict

    #Reading datasets from parquet files from your local path
    def read_parquet(self):
        logger.info("Reading datasets from Parquet files...")
        try:
            self.df_dict['alerts'] = pd.read_parquet('path/to/your/alerts_data')
            self.df_dict['acc_prty'] = pd.read_parquet('path/to/your/account_party_data')
            self.df_dict['loans'] = pd.read_parquet('path/to/your/loans_data')
            self.df_dict['risk'] = pd.read_parquet('path/to/your/risk_data')
            logger.info("Successfully read all Parquet files.")
        except Exception as e:
            logger.error(f"Error reading Parquet files: {e}")
            raise
        return self.df_dict  

    # Pulls data from the specified source.
    def pull(self, data_source='denodo'):
        logger.info(f"Initiating data pull from source: {data_source}")
        if data_source == 'denodo':
            return self.denodo_pull()
        elif data_source == 'parquet':
            return self.read_parquet()
        else:
            logger.error(f"Unsupported data source: {data_source}")
            raise ValueError(f"Unsupported data source: {data_source}")
            