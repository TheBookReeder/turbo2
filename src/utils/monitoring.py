"""
Monitoring and health check utilities.
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Any

from prometheus_client import Counter, Histogram, Gauge, start_http_server
import psutil

from config.settings import Settings
from src.core.exceptions import ConnectionError

logger = logging.getLogger(__name__)

# Prometheus metrics
pipeline_runs = Counter('aml_pipeline_runs_total',
                        'Total pipeline runs',
                        ['status'])
predictions_counter = Counter('aml_predictions_total',
                              'Total predictions made')
pipeline_duration = Histogram('aml_pipeline_duration_seconds',
                              'Pipeline execution time')
active_connections = Gauge('aml_active_db_connections',
                           'Active database connections')
memory_usage = Gauge('aml_memory_usage_bytes',
                     'Memory usage in bytes')
cpu_usage = Gauge('aml_cpu_usage_percent',
                  'CPU usage percentage')


@dataclass
class HealthStatus:
    """Container for health check results."""
    is_healthy: bool
    checks: Dict[str, bool]
    issues: List[str]
    timestamp: datetime


class MetricsCollector:
    """
    Collects and exposes metrics for monitoring.
    """

    def __init__(self, settings: Settings):
        """Initialise metrics collector."""
        self.settings = settings
        self.metrics_server = None
        self._collection_task = None

    def start_metrics_server(self) -> None:
        """Start Prometheus metrics server."""
        if self.settings.monitoring.enabled:
            try:
                start_http_server(self.settings.monitoring.metrics_port)
                logger.info(f"Metrics server started on port {self.settings.monitoring.metrics_port}")

                # Start system metrics collection
                self._collection_task = asyncio.create_task(self._collect_system_metrics())
            except Exception as e:
                logger.error(f"Failed to start metrics server: {e}")

    def stop_metrics_server(self) -> None:
        """Stop metrics collection."""
        if self._collection_task:
            self._collection_task.cancel()

    @staticmethod
    async def _collect_system_metrics() -> None:
        """Continuously collect system metrics."""
        while True:
            try:
                # Memory usage
                memory = psutil.virtual_memory()
                memory_usage.set(memory.used)

                # CPU usage
                cpu_percent = psutil.cpu_percent(interval=1)
                cpu_usage.set(cpu_percent)

                await asyncio.sleep(30)  # Collect every 30 seconds
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error collecting system metrics: {e}")

    @staticmethod
    def record_pipeline_start() -> None:
        """Record pipeline start."""
        pipeline_runs.labels(status='started').inc()

    @staticmethod
    def record_pipeline_success(predictions_count: int, processing_time: float) -> None:
        """Record successful pipeline execution."""
        pipeline_runs.labels(status='success').inc()
        predictions_counter.inc(predictions_count)
        pipeline_duration.observe(processing_time)

    @staticmethod
    def record_pipeline_failure(error: str) -> None:
        """Record pipeline failure."""
        pipeline_runs.labels(status='failed').inc()
        logger.error(f"Pipeline failed: {error}")

    @staticmethod
    def record_validation_failure(errors: List[str]) -> None:
        """Record data validation failure."""
        pipeline_runs.labels(status='validation_failed').inc()
        logger.warning(f"Validation failed: {errors}")

    @staticmethod
    def record_persistence_failure(error: str) -> None:
        """Record data persistence failure."""
        logger.error(f"Persistence failed: {error}")


class HealthChecker:
    """Performs health checks on system components."""

    def __init__(self, settings: Settings):
        """Initialize health checker."""
        self.settings = settings

    async def check_all(self) -> HealthStatus:
        """
        Perform all health checks.

        Returns:
            HealthStatus with results
        """
        checks = {}
        issues = []

        # Check database connectivity
        db_check = await self._check_database_connectivity()
        checks['database'] = db_check
        if not db_check:
            issues.append("Database connection failed")

        # Check ADLS connectivity
        adls_check = await self._check_adls_connectivity()
        checks['adls'] = adls_check
        if not adls_check:
            issues.append("ADLS connection failed")

        # Check model availability
        model_check = self._check_model_availability()
        checks['model'] = model_check
        if not model_check:
            issues.append("Model files not found")

        # Check disk space
        disk_check = self._check_disk_space()
        checks['disk_space'] = disk_check
        if not disk_check:
            issues.append("Insufficient disk space")

        # Check memory
        memory_check = self._check_memory()
        checks['memory'] = memory_check
        if not memory_check:
            issues.append("Insufficient memory")

        is_healthy = all(checks.values())

        return HealthStatus(
            is_healthy=is_healthy,
            checks=checks,
            issues=issues,
            timestamp=datetime.now()
        )

    async def _check_database_connectivity(self) -> bool:
        """Check database connectivity."""
        try:
            # Import here to avoid circular dependency
            from src.data.connectors.denodo import DenodoConnector

            connector = DenodoConnector(self.settings)
            conn = connector.get_connection()
            conn.close()
            return True
        except Exception as e:
            logger.error(f"Database connectivity check failed: {e}")
            return False

    async def _check_adls_connectivity(self) -> bool:
        """Check ADLS connectivity."""
        try:
            # Import here to avoid circular dependency
            from src.data.connectors.adls import ADLSConnector

            connector = ADLSConnector(self.settings)
            await connector.__aexit__(None, None, None)
            return True
        except Exception as e:
            logger.error(f"ADLS connectivity check failed: {e}")
            return False

    def _check_model_availability(self) -> bool:
        """Check if model files exist."""
        from pathlib import Path

        model_path = Path(self.settings.model.path)
        ohe_path = Path(self.settings.model.ohe_path)

        return model_path.exists() and ohe_path.exists()

    def _check_disk_space(self, min_gb: float = 5.0) -> bool:
        """Check available disk space."""
        disk = psutil.disk_usage('/')
        available_gb = disk.free / (1024 ** 3)
        return available_gb >= min_gb

    def _check_memory(self, min_gb: float = 2.0) -> bool:
        """Check available memory."""
        memory = psutil.virtual_memory()
        available_gb = memory.available / (1024 ** 3)
        return available_gb >= min_gb
