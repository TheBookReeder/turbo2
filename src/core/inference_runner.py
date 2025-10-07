"""
Production-ready inference runner for an AML alert scoring system.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple, Any

import numpy as np
import pandas as pd

from src.core.exceptions import (
    DataProcessingError,
    ModelPredictionError,
    ConfigurationError
)
from src.data.connectors.denodo import DenodoConnector
from src.data.readers.data_reader import DataReader
from src.data.readers.query_manager import QueryManager
from src.data.writers.data_writer import DataWriter
from src.features.feature_store import FeatureStore
from src.models.model_manager import ModelManager
from src.models.predictor import Predictor
from src.models.explainer import ModelExplainer
from src.pipeline.preprocessor import Preprocessor
from src.pipeline.validator import PipelineValidator
from src.utils.monitoring import MetricsCollector
from config.settings import Settings

logger = logging.getLogger(__name__)

@dataclass
class InferenceResult:
    """Container for inference results."""
    success: bool
    message: str
    predictions_count: int
    predictions_df: Optional[pd.DataFrame] = None
    explanations_df: Optional[pd.DataFrame] = None
    processing_time: float = 0.0
    metadata: Dict[str, Any] = None



class InferenceRunner:
    """
    Orchestrates the end-to-end inference pipeline for AML alert scoring.

    This class coordinates data extraction, feature engineering, model prediction,
    and result persistence following production best practices.
    """

    def __init__(
            self,
            settings: Settings,
            query_manager: QueryManager,
            data_reader: Optional[DataReader] = None,
            data_writer: Optional[DataWriter] = None,
            feature_store: Optional[FeatureStore] = None,
            model_manager: Optional[ModelManager] = None,
            metrics_collector: Optional[MetricsCollector] = None
    ):
        """
        Initialise the inference runner with dependency injection.

        Args:
            settings: Application settings
            query_manager: Query management interface
            data_reader: Data reading interface
            data_writer: Data writing interface
            feature_store: Feature engineering manager
            model_manager: Model management interface
            metrics_collector: Metrics collection interface
        """
        self.settings = settings
        self.query_manager = query_manager

        # If a data_reader is not provided, create a default one with a Denodo connector.
        # This is where we "inject" the specific connector dependency.
        if data_reader:
            self.data_reader = data_reader
        else:
            denodo_connector = DenodoConnector(settings)
            self.data_reader = DataReader(connector=denodo_connector,
                                          query_manager=self.query_manager,
                                          settings=settings)

        self.data_writer = data_writer or DataWriter(settings)
        self.feature_store = feature_store or FeatureStore(settings)
        self.model_manager = model_manager or ModelManager(settings)
        self.metrics_collector = metrics_collector or MetricsCollector(settings)

        # Initialise components
        self.preprocessor = Preprocessor(settings)
        self.validator = PipelineValidator(settings)
        self.predictor = Predictor(settings)
        self.explainer = None

        if settings.explanations.enabled:
            self.explainer = ModelExplainer(
                model=self.model_manager.get_model(),
                settings=settings
            )

        self._validate_configuration()
        logger.info("InferenceRunner initialized successfully")

    async def run(self) -> InferenceResult:
        """
        Execute the complete inference pipeline.

        Returns:
            InferenceResult containing predictions and metadata
        """
        start_time = datetime.now(timezone.utc)

        try:
            # Record pipeline start
            self.metrics_collector.record_pipeline_start()

            # Step 1: Data Extraction
            logger.info("Starting data extraction...")
            raw_data = await self._extract_data()

            if not raw_data or all(df.empty for df in raw_data.values()):
                logger.warning("No data available for processing")
                return self._create_empty_result("No data available")

            # Step 2: Data Validation
            logger.info("Validating input data...")
            validation_results = self.validator.validate_raw_data(raw_data)
            if not validation_results.is_valid:
                logger.error(f"Data validation failed: {validation_results.errors}")
                self.metrics_collector.record_validation_failure(validation_results.errors)
                return self._create_empty_result(f"Validation failed: {validation_results.errors}")

            # Step 3: Feature Engineering
            logger.info("Generating features...")
            features_df = await self._generate_features(raw_data)

            if features_df.empty:
                logger.warning("Feature generation resulted in empty dataset")
                return self._create_empty_result("No features generated")

            # Step 4: Preprocessing
            logger.info("Preprocessing features...")
            model_input, metadata = await self._preprocess_features(features_df)

            # Step 5: Model Prediction
            logger.info("Running model predictions...")
            predictions_df = await self._predict(model_input, metadata)

            # Step 6: Generate Explanations (if enabled)
            explanations_df = None
            if self.explainer and not predictions_df.empty:
                logger.info("Generating model explanations...")
                explanations_df = await self._generate_explanations(
                    model_input,
                    predictions_df
                )

            # Step 7: Persist Results
            logger.info("Persisting results...")
            await self._persist_results(predictions_df, explanations_df)

            # Calculate processing time
            processing_time = (datetime.now(timezone.utc) - start_time).total_seconds()

            # Record success metrics
            self.metrics_collector.record_pipeline_success(
                predictions_count=len(predictions_df),
                processing_time=processing_time
            )

            return InferenceResult(
                success=True,
                message="Inference completed successfully",
                predictions_count=len(predictions_df),
                predictions_df=predictions_df,
                explanations_df=explanations_df,
                processing_time=processing_time,
                metadata={
                    'model_version': self.settings.model.version,
                    'threshold': self.settings.model.threshold,
                    'timestamp': datetime.now(timezone.utc).isoformat()
                }
            )

        except Exception as e:
            logger.exception(f"Inference pipeline failed: {e}")
            self.metrics_collector.record_pipeline_failure(str(e))

            processing_time = (datetime.now(timezone.utc) - start_time).total_seconds()

            return InferenceResult(
                success=False,
                message=f"Pipeline failed: {str(e)}",
                predictions_count=0,
                processing_time=processing_time
            )

    def _validate_configuration(self) -> None:
        """Validate that all required configuration is present."""
        required_settings = [
            'model.path',
            'model.threshold',
            'database.denodo.server',
            'adls.file_system'
        ]

        for setting_path in required_settings:
            if not self._check_nested_setting(setting_path):
                raise ConfigurationError(f"Missing required setting: {setting_path}")

    def _check_nested_setting(self, path: str) -> bool:
        """Check if a nested setting exists."""
        parts = path.split('.')
        obj = self.settings
        for part in parts:
            if not hasattr(obj, part):
                return False
            obj = getattr(obj, part)
        return obj is not None

    async def _extract_data(self) -> Dict[str, pd.DataFrame]:
        """
        Extract data from configured sources.

        Returns:
            Dictionary of dataframes by dataset name
        """
        try:
            return await self.data_reader.read_all_datasets()
        except Exception as e:
            logger.error(f"Data extraction failed: {e}")
            raise DataProcessingError(f"Failed to extract data: {e}")

    async def _generate_features(self, raw_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Generate features from raw data.

        Args:
            raw_data: Dictionary of raw dataframes

        Returns:
            DataFrame with engineered features
        """
        try:
            # Clean data
            cleaned_data = self.preprocessor.clean_data(
                raw_data,
                threshold=self.settings.processing.missing_threshold
            )

            # Generate features
            features = await self.feature_store.generate_all_features(cleaned_data)

            # Assemble final feature matrix
            final_features = self.feature_store.assemble_features(features)

            # Validate feature quality
            feature_validation = self.validator.validate_features(final_features)
            if not feature_validation.is_valid:
                logger.warning(f"Feature validation warnings: {feature_validation.warnings}")

            return final_features

        except Exception as e:
            logger.error(f"Feature generation failed: {e}")
            raise DataProcessingError(f"Failed to generate features: {e}")

    async def _preprocess_features(
            self,
            features_df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Preprocess features for model input.

        Args:
            features_df: DataFrame with raw features

        Returns:
            Tuple of (model_input, metadata)
        """
        try:
            # Extract metadata
            metadata = self.preprocessor.extract_metadata(features_df)

            # Prepare model input
            model_input = self.preprocessor.prepare_model_matrix(features_df)

            # Final validation
            if model_input.empty:
                raise DataProcessingError("Preprocessing resulted in empty dataset")

            return model_input, metadata

        except Exception as e:
            logger.error(f"Feature preprocessing failed: {e}")
            raise DataProcessingError(f"Failed to preprocess features: {e}")

    async def _predict(
            self,
            model_input: pd.DataFrame,
            metadata: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Generate model predictions.

        Args:
            model_input: Preprocessed features
            metadata: Associated metadata

        Returns:
            DataFrame with predictions and metadata
        """
        try:
            # Generate predictions
            prediction_result = self.predictor.predict(model_input)

            # Format predictions
            predictions_df = self._format_predictions(
                prediction_result,
                metadata
            )

            # Validate predictions
            prediction_validation = self.validator.validate_predictions(predictions_df)
            if not prediction_validation.is_valid:
                logger.warning(f"Prediction validation warnings: {prediction_validation.warnings}")

            return predictions_df

        except Exception as e:
            logger.error(f"Model prediction failed: {e}")
            raise ModelPredictionError(f"Failed to generate predictions: {e}")

    def _format_predictions(
            self,
            prediction_result: Any,
            metadata: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Format predictions with metadata and additional fields.

        Args:
            prediction_result: Raw prediction results
            metadata: Associated metadata

        Returns:
            Formatted predictions DataFrame
        """
        predictions_df = metadata.copy()

        # Add prediction results
        predictions_df['prediction_flag'] = prediction_result.labels
        predictions_df['prediction_probability'] = prediction_result.scores

        # Map to human-readable labels
        label_map = {1: 'True Positive', 0: 'False Positive'}
        predictions_df['prediction_label'] = predictions_df['prediction_flag'].map(label_map)

        # Add confidence levels
        predictions_df['confidence_level'] = self._calculate_confidence_level(
            prediction_result.scores
        )

        # Add system metadata
        predictions_df['model_name'] = self.model_manager.get_model_name()
        predictions_df['model_version'] = self.settings.model.version
        predictions_df['scoring_timestamp'] = datetime.now(timezone.utc).isoformat()
        predictions_df['scored_by'] = self.settings.app.scorer_name
        predictions_df['scoring_id'] = [str(uuid.uuid4()) for _ in range(len(predictions_df))]

        return predictions_df

    def _calculate_confidence_level(self, scores: pd.Series) -> pd.Series:
        """
        Calculate confidence levels based on prediction scores.

        Args:
            scores: Prediction probabilities

        Returns:
            Series with confidence level labels
        """
        conditions = [
            scores < self.settings.confidence.low_threshold,
            scores.between(
                self.settings.confidence.low_threshold,
                self.settings.confidence.high_threshold
            ),
            scores >= self.settings.confidence.high_threshold
        ]

        labels = ['Low', 'Medium', 'High']

        return pd.Series(np.select(conditions, labels), index=scores.index)

    async def _generate_explanations(
            self,
            model_input: pd.DataFrame,
            predictions_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Generate model explanations using SHAP.

        Args:
            model_input: Features used for prediction
            predictions_df: Prediction results

        Returns:
            DataFrame with feature explanations
        """
        try:
            return await self.explainer.explain(
                model_input,
                predictions_df
            )
        except Exception as e:
            logger.warning(f"Failed to generate explanations: {e}")
            # Return empty dataframe on failure (non-critical)
            return pd.DataFrame()

    async def _persist_results(
            self,
            predictions_df: pd.DataFrame,
            explanations_df: Optional[pd.DataFrame]
    ) -> None:
        """
        Persist predictions and explanations to configured storage.

        Args:
            predictions_df: Predictions to persist
            explanations_df: Explanations to persist (optional)
        """
        try:
            # Write predictions
            await self.data_writer.write_predictions(predictions_df)

            # Write explanations if available
            if explanations_df is not None and not explanations_df.empty:
                await self.data_writer.write_explanations(explanations_df)

            logger.info("Results persisted successfully")

        except Exception as e:
            logger.error(f"Failed to persist results: {e}")
            # Don't fail the pipeline if persistence fails
            # Results are still available in memory
            self.metrics_collector.record_persistence_failure(str(e))

    def _create_empty_result(self, message: str) -> InferenceResult:
        """
        Create an empty result for cases where processing cannot continue.

        Args:
            message: Descriptive message

        Returns:
            InferenceResult with empty data
        """
        return InferenceResult(
            success=False,
            message=message,
            predictions_count=0,
            predictions_df=pd.DataFrame(),
            explanations_df=pd.DataFrame()
        )