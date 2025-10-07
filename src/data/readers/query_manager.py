import logging
from pathlib import Path
from typing import Dict, Any

logger = logging.getLogger(__name__)


class QueryManager:
    """
    Loads, manages, and formats parameterised SQL queries from a file.

    This manager uses a '-- name:' convention to identify and parse
    distinct queries from a single .sql file. It loads all queries into
    memory upon initialisation for efficient retrieval.
    """

    def __init__(self, query_file_path: Path):
        """
        Initialises the QueryManager and loads queries from the specified file.

        Args:
            query_file_path: The path to the .sql file containing the queries.

        Raises:
            FileNotFoundError: If the specified query file does not exist.
        """
        if not query_file_path.exists():
            logger.error(f"Query file not found at: {query_file_path}")
            raise FileNotFoundError(f"Query file not found: {query_file_path}")

        self.query_file_path = query_file_path
        self._queries: Dict[str, str] = self._load_queries()
        logger.info(
            f"Successfully loaded {len(self._queries)} queries from {self.query_file_path.name}")

    def _load_queries(self) -> Dict[str, str]:
        """
        Parses the SQL file and extracts named queries.

        Queries are expected to be separated by a line starting with '-- name:'.
        Each query is terminated by a semicolon ';'.

        Returns:
            A dictionary mapping query names to SQL query strings.
        """
        queries = {}
        try:
            with open(self.query_file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Split the file content by the semicolon that terminates each query
            sql_blocks = [block.strip() for block in content.split(';') if
                          block.strip()]

            for block in sql_blocks:
                lines = block.splitlines()
                first_line = lines[0].strip()
                if first_line.startswith('-- name:'):
                    query_name = first_line.replace('-- name:', '').strip()
                    query_sql = '\n'.join(lines[1:]).strip()
                    if query_name in queries:
                        logger.warning(
                            f"Duplicate query name '{query_name}' found. Overwriting.")
                    queries[query_name] = query_sql

        except Exception as e:
            logger.exception(
                f"Failed to load or parse query file {self.query_file_path}: {e}")
            raise IOError(
                f"Could not process query file: {self.query_file_path}") from e

        return queries

    def get_query(self, name: str) -> str:
        """
        Retrieves a query by name and formats it with the given parameters.

        Args:
            name: The name of the query to retrieve.
            **kwargs: Keyword arguments to format the query string.

        Returns:
            The formatted SQL query string.

        Raises:
            KeyError: If the query name is not found.
        """
        try:
            query_template = self._queries[name]
            return query_template
        except KeyError:
            logger.error(
                f"Query '{name}' not found in {self.query_file_path.name}.")
            raise KeyError(f"Query '{name}' not found.")
        except Exception as e:
            logger.error(f"Failed to format query '{name}': {e}")
            raise