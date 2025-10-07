import logging
from socket import gethostname

import jaydebeapi
from config.settings import Settings
from src.data.connectors.base import DatabaseConnector  # Import the base class

# Configure logger for the module
logger = logging.getLogger(__name__)


class DenodoConnector(DatabaseConnector):  # Inherit from our base class
    """
    A reusable connector for establishing a connection to a Denodo database.

    This class implements the DatabaseConnector interface for Denodo.
    """

    def __init__(self, settings: Settings):
        """
        Initialises the DenodoConnector with database settings.

        Args:
            settings: A Pydantic settings object containing Denodo connection details.
        """
        super().__init__()  # Initialise the parent class
        try:
            denodo_settings = settings.denodo
            self.server: str = denodo_settings.server
            self.database: str = denodo_settings.database
            self.port: int = denodo_settings.port
            self.driver_path: str = denodo_settings.driver_path
            self.username: str = denodo_settings.username
            self.password: str = denodo_settings.password
            self.client_hostname: str = gethostname()

        except AttributeError as e:
            logger.error(f"Missing required Denodo setting: {e}")
            raise AttributeError(
                "Settings object is missing a required Denodo configuration.") from e

    def get_connection(self) -> jaydebeapi.Connection:
        """
        Creates and returns a JDBC connection to Denodo.

        Returns:
            A jaydebeapi.Connection object to the Denodo database.
        """
        jdbc_url = (
            f"jdbc:vdb://{self.server}:{self.port}/{self.database}"
            f"?userAgent=Python-{self.client_hostname}"
            "&ssl=true&sslTrustServerCertificate=true"
        )
        jclassname = "com.denodo.vdp.jdbc.Driver"

        try:
            logger.info(
                f"Attempting to connect to Denodo: '{self.database}'...")
            self.connection = jaydebeapi.connect(
                jclassname,
                jdbc_url,
                [self.username, self.password],
                jars=[self.driver_path]
            )
            logger.info("Successfully established connection to Denodo.")
            return self.connection

        except jaydebeapi.Error as e:
            logger.error(f"Failed to connect to Denodo: {e}")
            raise

    def close_connection(self) -> None:
        """Closes the Denodo database connection if it is open."""
        if self.connection:
            logger.info("Closing Denodo connection.")
            self.connection.close()
            self.connection = None