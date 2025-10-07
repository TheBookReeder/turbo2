"""
Custom exceptions for the AML inference system.
"""

#TODO: fille this in with good stuff

class AMLException(Exception):
    """Base exception for AML system."""
    pass


class ConfigurationError(AMLException):
    """Raised when configuration is invalid or missing."""
    pass


class DataProcessingError(AMLException):
    """Raised when data processing fails."""
    pass


class FeatureEngineeringError(AMLException):
    """Raised when feature engineering fails."""
    pass


class ModelPredictionError(AMLException):
    """Raised when model prediction fails."""
    pass


class DataValidationError(AMLException):
    """Raised when data validation fails."""
    pass


class ConnectionError(AMLException):
    """Raised when database connection fails."""
    pass


class PersistenceError(AMLException):
    """Raised when data persistence fails."""
    pass
