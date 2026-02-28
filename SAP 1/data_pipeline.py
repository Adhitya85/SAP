"""
Data preprocessing pipeline for Phase A (Offline Training).
Handles encoding, scaling, and artifact persistence.
"""

import pickle
import os
from typing import Tuple, List, Dict, Any
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import config
from utils import get_logger, DataPreprocessingException

logger = get_logger(__name__)


class DataPreprocessor:
    """Handles data preprocessing, encoding, and scaling."""

    def __init__(self):
        self.encoder: OneHotEncoder = None
        self.scaler: StandardScaler = None
        self.encoded_feature_names: List[str] = None
        self.demographic_encoded_features: List[str] = None

    def fit_and_transform(
        self, data: pd.DataFrame
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Fit encoder and scaler on training data.

        Args:
            data: DataFrame with raw features

        Returns:
            X_processed: Preprocessed features (n_samples, n_features)
            feature_names: Names of all features in order
        """
        logger.info(f"Starting data preprocessing on {len(data)} samples")

        try:
            # Separate demographic and behavioral features
            demographic_cols = [
                col for col in config.DEMOGRAPHIC_FEATURES if col in data.columns
            ]
            behavioral_cols = [
                col for col in config.BEHAVIORAL_FEATURES if col in data.columns
            ]

            # One-hot encode categorical demographic features
            if demographic_cols:
                try:
                    # Try newer scikit-learn version (1.2+)
                    self.encoder = OneHotEncoder(
                        sparse_output=False, handle_unknown="ignore", drop="if_binary"
                    )
                except TypeError:
                    # Fallback for older scikit-learn versions
                    self.encoder = OneHotEncoder(
                        sparse=False, handle_unknown="ignore", drop="if_binary"
                    )
                X_demographic_encoded = self.encoder.fit_transform(data[demographic_cols])

                self.demographic_encoded_features = self.encoder.get_feature_names_out(
                    demographic_cols
                ).tolist()
                logger.info(
                    f"Encoded {len(demographic_cols)} demographic features -> "
                    f"{len(self.demographic_encoded_features)} encoded features"
                )
            else:
                X_demographic_encoded = np.array([])
                self.demographic_encoded_features = []

            # Scale behavioral features
            if behavioral_cols:
                self.scaler = StandardScaler()
                X_behavioral_scaled = self.scaler.fit_transform(data[behavioral_cols])
            else:
                X_behavioral_scaled = np.array([])
                behavioral_cols = []

            # Combine
            if X_demographic_encoded.size > 0 and X_behavioral_scaled.size > 0:
                X_processed = np.hstack(
                    [X_demographic_encoded, X_behavioral_scaled]
                )
                self.encoded_feature_names = (
                    self.demographic_encoded_features + behavioral_cols
                )
            elif X_demographic_encoded.size > 0:
                X_processed = X_demographic_encoded
                self.encoded_feature_names = self.demographic_encoded_features
            else:
                X_processed = X_behavioral_scaled
                self.encoded_feature_names = behavioral_cols

            logger.info(
                f"Data preprocessing complete. Shape: {X_processed.shape}, "
                f"Features: {len(self.encoded_feature_names)}"
            )

            return X_processed, self.encoded_feature_names

        except Exception as e:
            logger.error(f"Data preprocessing failed: {e}")
            raise DataPreprocessingException(f"Preprocessing error: {e}")

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        """
        Transform raw data using fitted encoder and scaler.
        Used during simulation.

        Args:
            data: DataFrame with raw features

        Returns:
            X_processed: Preprocessed features
        """
        if self.encoder is None or self.scaler is None:
            raise DataPreprocessingException("Encoder/scaler not fitted. Call fit_and_transform first.")

        try:
            demographic_cols = [
                col for col in config.DEMOGRAPHIC_FEATURES if col in data.columns
            ]
            behavioral_cols = [
                col for col in config.BEHAVIORAL_FEATURES if col in data.columns
            ]

            if demographic_cols:
                X_demographic_encoded = self.encoder.transform(data[demographic_cols])
            else:
                X_demographic_encoded = np.array([])

            if behavioral_cols:
                X_behavioral_scaled = self.scaler.transform(data[behavioral_cols])
            else:
                X_behavioral_scaled = np.array([])

            if X_demographic_encoded.size > 0 and X_behavioral_scaled.size > 0:
                X_processed = np.hstack(
                    [X_demographic_encoded, X_behavioral_scaled]
                )
            elif X_demographic_encoded.size > 0:
                X_processed = X_demographic_encoded
            else:
                X_processed = X_behavioral_scaled

            return X_processed

        except Exception as e:
            logger.error(f"Transformation failed: {e}")
            raise DataPreprocessingException(f"Transformation error: {e}")

    def persist(self) -> None:
        """Save encoder and scaler to disk."""
        try:
            os.makedirs(config.MODELS_DIR, exist_ok=True)

            encoder_path = os.path.join(config.MODELS_DIR, config.ENCODER_FILE)
            with open(encoder_path, "wb") as f:
                pickle.dump(self.encoder, f)
            logger.info(f"Encoder persisted to {encoder_path}")

            scaler_path = os.path.join(config.MODELS_DIR, config.SCALER_FILE)
            with open(scaler_path, "wb") as f:
                pickle.dump(self.scaler, f)
            logger.info(f"Scaler persisted to {scaler_path}")

        except Exception as e:
            logger.error(f"Artifact persistence failed: {e}")
            raise DataPreprocessingException(f"Persistence error: {e}")

    @staticmethod
    def load() -> "DataPreprocessor":
        """Load encoder and scaler from disk."""
        preprocessor = DataPreprocessor()

        try:
            encoder_path = os.path.join(config.MODELS_DIR, config.ENCODER_FILE)
            with open(encoder_path, "rb") as f:
                preprocessor.encoder = pickle.load(f)

            scaler_path = os.path.join(config.MODELS_DIR, config.SCALER_FILE)
            with open(scaler_path, "rb") as f:
                preprocessor.scaler = pickle.load(f)

            # Reconstruct feature names
            if preprocessor.encoder is not None:
                demographic_cols = [
                    col
                    for col in config.DEMOGRAPHIC_FEATURES
                    if col in config.DEMOGRAPHIC_FEATURES
                ]
                preprocessor.demographic_encoded_features = (
                    preprocessor.encoder.get_feature_names_out(demographic_cols).tolist()
                )
                preprocessor.encoded_feature_names = (
                    preprocessor.demographic_encoded_features
                    + config.BEHAVIORAL_FEATURES
                )

            logger.info("Encoder and scaler loaded successfully")
            return preprocessor

        except Exception as e:
            logger.error(f"Failed to load preprocessor: {e}")
            raise DataPreprocessingException(f"Load error: {e}")
