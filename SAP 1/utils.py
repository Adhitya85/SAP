"""
Logging and error handling utilities.
"""

import logging
import sys
from typing import Optional
import config

# ============================================================================
# LOGGER SETUP
# ============================================================================


def get_logger(name: str) -> logging.Logger:
    """Get configured logger instance."""
    logger = logging.getLogger(name)

    if not logger.handlers:
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(config.LOG_LEVEL)
        formatter = logging.Formatter(config.LOG_FORMAT)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler
        try:
            file_handler = logging.FileHandler(config.LOG_FILE)
            file_handler.setLevel(config.LOG_LEVEL)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except Exception as e:
            logger.warning(f"Could not create file handler: {e}")

        logger.setLevel(config.LOG_LEVEL)

    return logger


# ============================================================================
# CUSTOM EXCEPTIONS
# ============================================================================


class SimulationException(Exception):
    """Base exception for simulation errors."""

    pass


class ModelNotTrainedException(SimulationException):
    """Raised when attempting simulation without trained model."""

    pass


class SchemaValidationException(SimulationException):
    """Raised when request schema validation fails."""

    pass


class FeatureMismatchException(SimulationException):
    """Raised when feature ordering or count mismatches."""

    pass


class DataPreprocessingException(SimulationException):
    """Raised during data preprocessing failures."""

    pass


class ArtifactLoadException(SimulationException):
    """Raised when loading persisted artifacts fails."""

    pass


class ParameterValidationException(SimulationException):
    """Raised when product parameters are invalid."""

    pass


# ============================================================================
# VALIDATION UTILITIES
# ============================================================================


def validate_model_artifacts_exist() -> bool:
    """Check if all required model artifacts exist."""
    import os

    import config

    required_files = [
        os.path.join(config.MODELS_DIR, config.PERSONA_MODEL_FILE),
        os.path.join(config.MODELS_DIR, config.BASELINE_MODEL_FILE),
        os.path.join(config.MODELS_DIR, config.SCALER_FILE),
        os.path.join(config.MODELS_DIR, config.ENCODER_FILE),
    ]

    return all(os.path.exists(f) for f in required_files)


def validate_feature_ordering(loaded_features: list, expected_features: list) -> bool:
    """Validate that feature ordering matches."""
    if len(loaded_features) != len(expected_features):
        return False
    return all(a == b for a, b in zip(loaded_features, expected_features))
