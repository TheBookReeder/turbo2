import logging
import urllib.parse
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, Connection
from src.data.connectors.base import DatabaseConnector  # Import the base class

# Configure logger for the module
logger = logging.getLogger(__name__)


class SqlServerConnector(DatabaseConnector):  # Inherit from our base class
    """
    A reusable connector for establishing a connection to a SQL Server database.

    This class implements the DatabaseConnector interface for SQL Server.
    """

    def __init__(self, settings: Any):
        """
        Initialises the SqlServerConnector with database settings.

        Args:
            settings: A Pydantic settings object with a 'sql_server' attribute.
        """
        super().__init__()  # Initialise the parent class
        try:
            sql_settings = settings.sql_server
            self.dialect: str = "mssql+pymssql"
            self.host: str = sql_settings.host
            self.port: int = sql_settings.port
            self.database: str = sql_settings.database
            self.username: str = sql_settings.username
            self.password: str = sql_settings.password
            self._engine: Engine = self._create_engine()


        except AttributeError as e:
            logger.error(f"Missing required SQL Server setting: {e}")
            raise AttributeError(
                "Settings object is missing a required SQL Server configuration.") from e

    def _create_engine(self) -> Engine:
        """Creates the SQLAlchemy engine."""
        try:
            encoded_password = urllib.parse.quote_plus(self.password)
            db_url = (
                f"{self.dialect}://{self.username}:{encoded_password}@"
                f"{self.host}:{self.port}/{self.database}"
            )
            logger.info(
                f"Creating SQLAlchemy engine for database '{self.database}'...")
            return create_engine(db_url)
        except Exception as e:
            logger.error(f"Failed to create SQLAlchemy engine: {e}")
            raise

    def get_connection(self) -> Connection:
        """
        Creates and returns a SQLAlchemy connection from the engine pool.

        Returns:
            A SQLAlchemy Connection object.
        """
        try:
            logger.info(
                f"Getting connection to SQL Server database '{self.database}'...")
            self.connection = self._engine.connect()
            logger.info("Successfully obtained SQL Server connection.")
            return self.connection
        except Exception as e:
            logger.error(f"Failed to get SQL Server connection: {e}")
            raise

    def close_connection(self) -> None:
        """Closes the SQL Server connection if it is open."""
        if self.connection and not self.connection.closed:
            logger.info("Closing SQL Server connection.")
            self.connection.close()
            self.connection = None