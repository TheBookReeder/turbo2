__author__ = 'Risuna Nkolele, Timothy Reeder'

from pathlib import Path
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

class DirectoryManager:
    """
      A utility class for managing and accessing various project directories
      such as data, models, and reports.
    """
    def __init__(self):
        """
        Initializes the Directory object by setting up paths for the working
        directory, data directory
        """
        base_path = os.getcwd()
        self._base_path = Path(base_path).resolve()

        self._config = self._base_path / "config"
        self._drivers = self._base_path / "driver"
        self._models = self._base_path / "models"
        self._queries = self._base_path / "queries"
        self._output = self._base_path / "output"
        self._reports = self._base_path / "reports"


        self._ensure_directories_exist()

    def _ensure_directories_exist(self):
        """Create directories if they don't exist."""
        for path in [self._config, self._drivers, self._models,
                     self._queries, self._output, self._reports]:
            path.mkdir(parents=True, exist_ok=True)

    @property
    def config_path(self) -> Path: return self._config
    @property
    def drivers_path(self) -> Path: return self._drivers
    @property
    def models_path(self) -> Path: return self._models
    @property
    def queries_path(self) -> Path: return self._queries
    @property
    def output_path(self) -> Path: return self._output
    @property
    def reports_path(self) -> Path: return self._reports

    def __repr__(self):
        return (
            f"DirectoryManager(base_path={self._base_path})\n"
            f"  output:  {self._config}\n"
            f"  drivers: {self._drivers}\n"
            f"  reports: {self._models}"
            f"  output:  {self._queries}\n"
            f"  drivers: {self._output}\n"
            f"  reports: {self._reports}"
        )
