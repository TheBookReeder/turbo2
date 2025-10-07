import asyncio
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text
from typing import Dict, Any, List, Hashable

from config.settings import Settings
from src.data.connectors.base import DatabaseConnector

logger = logging.getLogger(__name__)


class DataWriter:
    """
    Handles writing pandas DataFrames to SQL databases and Azure Data Lake Storage.

    This class uses dependency injection for its database connectors and is
    designed with an asynchronous interface to integrate with async frameworks.
    """

    def __init__(self, sql_connector: DatabaseConnector, settings: Settings):
        """
        Initialises the DataWriter.

        Args:
            sql_connector: An instance of a class that implements DatabaseConnector
                           (e.g., SqlServerConnector).
            settings: The application's Pydantic settings object.
        """
        self.sql_connector = sql_connector
        self.settings = settings
        logger.info("DataWriter initialised.")

    async def write_predictions(self, df: pd.DataFrame) -> None:
        """
        Writes model predictions to the configured SQL Server table.

        Args:
            df: The DataFrame containing prediction results.
        """
        # We can make table and schema names configurable in settings.py
        table_name = "predictions"
        schema = self.settings.sql_server.schema_name

        logger.info(
            f"Writing {len(df)} predictions to table '{schema}.{table_name}'.")
        await self._write_to_sql_upsert(df, table_name, schema)

    async def write_explanations(self, df: pd.DataFrame) -> None:
        """
        Writes model explanations to the configured SQL Server table.

        Args:
            df: The DataFrame containing explanation results.
        """
        table_name = "explanations"
        schema = self.settings.sql_server.schema_name

        logger.info(
            f"Writing {len(df)} explanations to table '{schema}.{table_name}'.")
        await self._write_to_sql_upsert(df, table_name, schema)

    async def _write_to_sql_upsert(self, df: pd.DataFrame, table_name: str,
                                   schema: str) -> None:
        """
        Private helper to perform an efficient bulk upsert using a stored procedure.
        """
        if df.empty:
            logger.warning(
                f"DataFrame for table '{table_name}' is empty. Nothing to write.")
            return

        # 1. Prepare the DataFrame
        df_prepared = df.copy()
        df_prepared["LoadDate"] = datetime.today().strftime("%Y-%m-%d")
        df_prepared.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_prepared = df_prepared.where(pd.notnull(df_prepared), None)

        # 2. Convert DataFrame to a list of dictionaries for the DB driver
        params_list: List[Dict[Hashable, Any]] = df_prepared.to_dict(orient='records')

        # 3. Define the stored procedure call
        sp_name = f"EXEC {schema}.usp_upsert_{table_name}"
        # Create a statement with named parameters based on the first row's keys
        param_names = ", ".join(
            [f"@{key}=:{key}" for key in params_list[0].keys()])
        sql_statement = text(f"{sp_name} {param_names}")

        try:
            # This function will be run in a separate thread
            def db_operation(_conn):
                # Using a transaction ensures that all rows are inserted or none are
                with _conn.begin():
                    _conn.execute(sql_statement, params_list)

            # 4. Use the connector's context manager to handle the connection
            with self.sql_connector as conn:
                # Run the synchronous DB operation in a thread to avoid blocking
                await asyncio.to_thread(db_operation, conn)

            logger.info(
                f"Successfully upserted {len(df_prepared)} rows via stored procedure: {sp_name}")
        except Exception:
            logger.error(
                f"Failed to call stored procedure for UPSERT into {schema}.{table_name}",
                exc_info=True)
            raise

    async def write_to_adls(self, df: pd.DataFrame, file_name: str) -> None:
        """
        Writes a pandas DataFrame to a CSV file in the configured ADLS mount path.

        Args:
            df: The DataFrame to write.
            file_name: The target file name (e.g., 'predictions.csv').
        """
        if not self.settings.adls.mount_path:
            logger.error("ADLS mount path is not configured in settings.")
            return

        try:
            # Build path using settings and pathlib for robustness
            mount_path = Path(self.settings.adls.mount_path)
            file_path = mount_path / self.settings.adls.directory / file_name

            # Ensure the directory exists
            file_path.parent.mkdir(parents=True, exist_ok=True)

            # This function will be run in a separate thread
            def file_operation():
                df.to_csv(file_path, index=False)

            # Run the synchronous file I/O in a thread
            await asyncio.to_thread(file_operation)

            logger.info(f"Successfully wrote CSV to ADLS path: {file_path}")
        except Exception:
            logger.error(f"Failed to write CSV to ADLS.", exc_info=True)
            raise