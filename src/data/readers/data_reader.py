import asyncio
import logging
from typing import Dict, List

import pandas as pd
from config.settings import Settings
from src.data.connectors.base import DatabaseConnector
from src.data.readers.query_manager import QueryManager

logger = logging.getLogger(__name__)


class DataReader:
    """
    Reads data from a database using a specified connector and query manager.

    This class orchestrates the fetching of multiple datasets, handling pagination
    and providing an asynchronous interface for concurrent data extraction.
    """

    def __init__(self, connector: DatabaseConnector,
                 query_manager: QueryManager, settings: Settings):
        """
        Initialises the DataReader.

        Args:
            connector: An instance of a class that implements DatabaseConnector.
            query_manager: An instance of QueryManager.
            settings: The application settings object.
        """
        self.connector = connector
        self.query_manager = query_manager
        self.batch_size = settings.processing.batch_size
        self.max_rows = settings.processing.max_rows

        # This mapping connects a logical dataset name to its query name in the .sql file
        self._dataset_query_map = {
            "alerts_data": "alerts_data",
            "loans_data": "loans_data",
            "acc_prty_data": "acc_prty_data",
            "risk_data": "risk_data"
        }
        logger.info("DataReader initialised.")

    async def read_all_datasets(self) -> Dict[str, pd.DataFrame]:
        """
        Asynchronously reads all configured datasets in parallel.

        Returns:
            A dictionary mapping dataset names to pandas DataFrames.
        """
        logger.info(
            f"Starting to read all datasets: {list(self._dataset_query_map.keys())}")

        # Create a list of concurrent tasks to run
        tasks = [
            self._read_paginated_data(query_name)
            for query_name in self._dataset_query_map.values()
        ]

        # Run all data fetching tasks concurrently and wait for them to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Combine the names and results into a dictionary, checking for errors
        final_data = {}
        for name, result in zip(self._dataset_query_map.keys(), results):
            if isinstance(result, Exception):
                logger.error(f"Failed to read dataset '{name}': {result}")
                # Depending on requirements, you might want to raise the exception
                # or return an empty DataFrame. We'll return an empty one for now.
                final_data[name] = pd.DataFrame()
            else:
                final_data[name] = result

        logger.info("Successfully finished reading all datasets.")
        return final_data

    async def _read_paginated_data(self, query_name: str) -> pd.DataFrame:
        """
        Reads data for a single query in pages and concatenates the results.

        Args:
            query_name: The name of the query to execute.

        Returns:
            A pandas DataFrame containing all the data for the query.
        """
        all_chunks: List[pd.DataFrame] = []
        offset = 0
        total_rows_fetched = 0

        logger.info(
            f"Reading data for query '{query_name}' in chunks of {self.batch_size}...")

        while total_rows_fetched < self.max_rows:
            query = self.query_manager.get_query(
                query_name,
                offset=offset,
                chunk_size=self.batch_size
            )

            try:
                # Use a 'with' block to ensure the connection is managed properly
                with self.connector as connection:
                    # Run the synchronous pandas read_sql in a separate thread
                    # to avoid blocking the asyncio event loop.
                    chunk_df = await asyncio.to_thread(
                        pd.read_sql, query, connection
                    )

            except Exception as e:
                logger.error(
                    f"Database error while executing query '{query_name}': {e}")
                # Stop reading for this query if an error occurs
                break

            if chunk_df.empty:
                # No more data to fetch
                break

            all_chunks.append(chunk_df)
            rows_in_chunk = len(chunk_df)
            total_rows_fetched += rows_in_chunk

            if rows_in_chunk < self.batch_size:
                # This was the last page of data
                break

            offset += self.batch_size

        if not all_chunks:
            logger.warning(f"No data returned for query '{query_name}'.")
            return pd.DataFrame()

        logger.info(
            f"Finished reading for '{query_name}', total rows fetched: {total_rows_fetched}.")
        return pd.concat(all_chunks, ignore_index=True)