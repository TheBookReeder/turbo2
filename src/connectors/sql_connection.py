import os
import urllib.parse
from sqlalchemy import create_engine
import logging

# Configure logger
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataConnector:
    """
    A utility class for managing SQL database connections using credentials
    stored in Azure DevOps pipeline environment variables.
    """

    def load_db_credentials(self):
        """
        Loads database credentials from environment variables.
        """
        username = os.environ["SQL_USER"]
        password = os.environ["SQL_PASSWORD"]

        if not username or not password:
            e_str = "Environment variables SQL_USER or SQL_PASSWORD are not set."
            logger.error(e_str)
            raise EnvironmentError(e_str)
        return username, password

    def create_db_engine(self):
        """
        Creates a SQLAlchemy engine using credentials and connection details from environment variables.
        """
        username, password = self.load_db_credentials()

        database_config = {
            'dialect': 'mssql+pymssql',
            'username': username,
            'password': password,
            'host': os.environ["SQL_HOST"],
            'port': 4802,
            'database': os.environ["SQL_DB"]
        }

        encoded_password = urllib.parse.quote_plus(database_config['password'])

        url_str = "{dialect}://{username}:{password}@{host}:{port}/{database}"
        db_url = url_str.format(dialect=database_config['dialect'],
                                username=database_config['username'],
                                password=encoded_password,
                                host=database_config['host'],
                                port=database_config['port'],
                                database=database_config['database'])

        logger.info("Creating database engine...")
        engine = create_engine(db_url)
        logger.info("Database engine created successfully.")
        return engine
