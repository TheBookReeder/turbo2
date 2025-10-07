import os
import logging
import jaydebeapi as dbdriver
from socket import gethostname
from config.config_loader import ConfigLoader
from utils.directory_manager import DirectoryManager

# Configure logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DenodoConnector:
    """
    A connector class for Denodo using connection details and credentials from environment variables.
    """
    def __init__(self):
        config = ConfigLoader.load_config()
        self.server = os.environ['SERVER']
        self.database = os.environ['DATABASE']
        self.dirs = DirectoryManager()
        self.port = "9999"
        self.driver_path = self.dirs.drivers_path/config['driver']['filename']

        if not all([self.server, self.port, self.database, self.driver_path]):
            logger.error("Environment variables (server, port, database, "
                         "jdbc_driver) are not set.")
            raise EnvironmentError("One or more required environment variables "
                                   "(server, port, database, jdbc_driver) are "
                                   "not set.")

        self.client_hostname = gethostname()

    @staticmethod
    def load_credentials():
        """
        Loads Denodo credentials from environment variables.
        """
        username = os.environ['DB_USER']
        password = os.environ['DB_PASSWORD']

        if not username or not password:
            e_str = "Environment variables DB_USER or DB_PASSWORD are not set."
            logger.error(e_str)
            raise EnvironmentError(e_str)

        return username, password

    def get_connection(self):
        """
        Creates and returns a JDBC connection to Denodo.
        """
        username, password = self.load_credentials()

        jdbc_url = (
            f"jdbc:vdb://{self.server}:{self.port}/{self.database}"
            f"?userAgent=Python-{self.client_hostname}"
            f"&ssl=true&sslTrustServerCertificate=true"
        )
        try:
            logger.info("Attempting to connect to Denodo...")
            conn = dbdriver.connect(
                 "com.denodo.vdp.jdbc.Driver",
                 jdbc_url,
                 [username, password],
                  [str(self.driver_path)]
            )
            logger.info("Successfully connected to Denodo.")
            return conn

        except ConnectionError as e:
            logger.exception("Failed to connect to Denodo.")    
        