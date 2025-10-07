"""
Connector for Azure Data Lake Storage Gen2.
"""

import logging

from azure.core.exceptions import ClientAuthenticationError
from azure.identity.aio import DefaultAzureCredential
from azure.storage.filedatalake.aio import DataLakeServiceClient, FileSystemClient
from config.settings import Settings
from src.data.connectors.base import DatabaseConnector

# Configure logger for the module
logger = logging.getLogger(__name__)


class ADLSConnector(DatabaseConnector):
    """
    A reusable connector for establishing a client to Azure Data Lake Storage.

    This class implements the DatabaseConnector interface for ADLS. The "connection"
    it provides is an asynchronous `FileSystemClient` which is used to
    interact with a specific file system (container) in the storage account.
    """

    def __init__(self, settings: Settings):
        """
        Initialises the ADLSConnector with storage account settings.

        Args:
            settings: A Pydantic settings object containing ADLS connection details.
        """
        super().__init__()
        adls_settings = getattr(settings, "adls", None)
        if not adls_settings:
            logger.error("Settings object is missing the required 'adls' configuration.")
            raise AttributeError("Settings object is missing a required ADLS configuration.")

        try:
            self.account_name: str = adls_settings.account_name
            self.file_system: str = adls_settings.file_system
            self.account_url: str = f"https://{self.account_name}.dfs.core.windows.net"
            self.credential = DefaultAzureCredential()
        except AttributeError as e:
            logger.error(f"A required setting is missing within the 'adls' configuration: {e}")
            raise

    async def get_connection(self) -> "FileSystemClient":
        """
        Creates and returns an authenticated `FileSystemClient`.

        This client is used to perform operations within a specific ADLS file system.

        Returns:
            An asynchronous FileSystemClient object.
        """
        # Use the top-level service client to ensure authentication and get the file system client
        service_client = DataLakeServiceClient(
            account_url=self.account_url, credential=self.credential
        )

        logger.info(
            f"Attempting to get client for ADLS file system: '{self.file_system}'..."
        )
        try:
            # Get the specific file system client from the authenticated service client
            self.connection = service_client.get_file_system_client(self.file_system)
            logger.info("Successfully created ADLS FileSystem client.")
            # We must explicitly call __aenter__ on the connection to open its transport
            await self.connection.__aenter__()
            return self.connection
        except ClientAuthenticationError as e:
            logger.error(f"Authentication failed for ADLS account '{self.account_name}': {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to create ADLS client: {e}")
            raise

    async def close_connection(self) -> None:
        """Closes the client and its underlying credential transport session."""
        if self.connection:
            logger.info("Closing ADLS client session.")
            # The client's __aexit__ handles closing its own transport
            await self.connection.__aexit__(None, None, None)
        elif self.credential:
            await self.credential.close() # Fallback if connection was never made