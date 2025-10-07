__author__ = "Risuna Nkolele"

import os
import pandas as pd
import numpy as np
import logging
from datetime import datetime
from src.connectors.sql_connection import DataConnector
from utils.directory_manager import Directory
from config.config_loader import ConfigLoader

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataWriter:
    """
    Handles writing pandas DataFrames to a SQL database using SQLAlchemy,
    and writing DataFrames or models to MinIO storage.
    """
    def __init__(self):
        self.connector = DataConnector
        self.engine = self.connector.create_db_engine()
        self.directory = Directory()
        
    #Writes DataFrame to a SQL table with a LoadDate column to indicate the date of insertion.
    def write_to_sql(self, df, table_name, if_exists="append", schema="dbo"):
        df["LoadDate"] = datetime.today().strftime("%Y-%m-%d")
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df = df.where(pd.notnull(df), None)

        try:
            with self.engine.connect() as conn:
                conn = conn.execution_options(isolation_level="AUTOCOMMIT")
                sp_name = f"{schema}.usp_upsert_{table_name}"

                for row in data:
                    conn.execute(
                        text(f"EXEC {sp_name} :params"),
                        {"params": row}
                    )
                logger.info(f"Upsert completed via stored procedure: {sp_name}")
        except Exception as e:
            logger.error(f"Failed to call stored procedure for UPSERT into {schema}.{table_name}", exc_info=True)

    #  Write a Pandas DataFrame as CSV to ADLS Gen2 using direct mount access.
    def write_to_adls(self, df, file_system_name, directory_name, file_name):
        config = ConfigLoader.load_config()

        try:
            #Path to mounted folder
            mount_path = os.path.join(config['adls_path']['adls_folder'], file_name)
            df.to_csv(mount_path, index=False)
            
            logger.info(f"CSV written to mount path: {mount_path}")
        except Exception as e:
            logger.error(f"Failed to write CSV to mount path: {mount_path}")
