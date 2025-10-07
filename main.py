"""
Main execution script for AML inference pipeline.
"""

import asyncio
import logging
import sys
from pathlib import Path

from src.core.inference_runner import InferenceRunner
from config.settings import Settings
from src.utils.monitoring import MetricsCollector, HealthChecker
from src.data.readers.query_manager import QueryManager

logger = logging.getLogger(__name__)


async def main():
    """Main execution function."""
    try:
        # Load settings
        settings = Settings()

        # Configure logging
        logging.basicConfig(
            level=settings.logging.level,
            format=settings.logging.format,
            handlers=[
                logging.FileHandler(settings.logging.file),
                logging.StreamHandler()
            ]
        )

        logger.info(f"Starting AML Inference Pipeline - Environment: {settings.app.environment}")

        # Initialize health checker
        health_checker = HealthChecker(settings)
        health_status = await health_checker.check_all()

        if not health_status.is_healthy:
            logger.error(f"Health check failed: {health_status.issues}")
            sys.exit(1)

        logger.info("All health checks passed")

        # Initialize metrics collector
        metrics_collector = MetricsCollector(settings)
        metrics_collector.start_metrics_server()

        # Initialise the query manager
        query_path = Path(settings.queries.inference_queries_path)
        query_manager = QueryManager(query_path)

        # Run inference
        runner = InferenceRunner(
            settings,
            query_manager=query_manager,
            metrics_collector=metrics_collector
        )
        result = await runner.run()

        # Log results
        if result.success:
            logger.info(
                f"Inference completed successfully. "
                f"Processed {result.predictions_count} predictions in "
                f"{result.processing_time:.2f} seconds"
            )
        else:
            logger.error(f"Inference failed: {result.message}")
            sys.exit(1)

    except Exception as e:
        logger.exception(f"Fatal error in main execution: {e}")
        sys.exit(1)
    finally:
        # Cleanup
        if 'metrics_collector' in locals():
            metrics_collector.stop_metrics_server()


if __name__ == "__main__":
    asyncio.run(main())