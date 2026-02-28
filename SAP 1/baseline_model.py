"""
Baseline behavioral model using Logistic Regression (Phase A, SUPERVISED).
Models baseline adoption probability independent of new products.
"""

import pickle
import os
from typing import Tuple, List
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import config
from utils import get_logger, DataPreprocessingException

logger = get_logger(__name__)


class BaselineModel:
    """Logistic Regression baseline adoption model."""

    def __init__(self):
        self.model: LogisticRegression = None
        self.feature_names: List[str] = None
        self.coefficients: np.ndarray = None
        self.intercept: float = None

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> float:
        """
        Fit logistic regression on demographic + behavioral + cluster features.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target vector (n_samples,) with binary adoption
            feature_names: List of feature names

        Returns:
            model_score: Cross-validation score
        """
        logger.info(f"Fitting baseline model on {X.shape[0]} samples, {X.shape[1]} features")

        try:
            self.feature_names = feature_names
            self.model = LogisticRegression(
                max_iter=config.BASELINE_MODEL_MAX_ITER,
                random_state=config.BASELINE_MODEL_RANDOM_STATE,
                verbose=config.BASELINE_MODEL_VERBOSE,
            )
            self.model.fit(X, y)

            self.coefficients = self.model.coef_[0]
            self.intercept = self.model.intercept_[0]

            # Compute performance metrics
            train_score = self.model.score(X, y)
            logger.info(f"Baseline model training score: {train_score:.4f}")

            # Log top feature importances
            feature_importance = np.abs(self.coefficients)
            top_indices = np.argsort(feature_importance)[-5:][::-1]
            logger.info("Top 5 feature importances:")
            for idx in top_indices:
                logger.info(
                    f"  {feature_names[idx]}: {self.coefficients[idx]:.4f}"
                )

            return train_score

        except Exception as e:
            logger.error(f"Baseline model fitting failed: {e}")
            raise DataPreprocessingException(f"Model fitting error: {e}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict adoption probability for samples.

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            probabilities: Adoption probabilities (n_samples,)
        """
        if self.model is None:
            raise DataPreprocessingException("Model not fitted")

        return self.model.predict_proba(X)[:, 1]

    def get_baseline_logit(self, X: np.ndarray) -> np.ndarray:
        """
        Compute logit (log-odds) for baseline adoption.

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            logits: Logit values (n_samples,)
        """
        if self.model is None:
            raise DataPreprocessingException("Model not fitted")

        logits = X @ self.coefficients + self.intercept
        return logits

    def persist(self) -> None:
        """Save baseline model to disk."""
        try:
            os.makedirs(config.MODELS_DIR, exist_ok=True)

            model_data = {
                "model": self.model,
                "feature_names": self.feature_names,
                "coefficients": self.coefficients,
                "intercept": self.intercept,
            }

            model_path = os.path.join(config.MODELS_DIR, config.BASELINE_MODEL_FILE)
            with open(model_path, "wb") as f:
                pickle.dump(model_data, f)

            logger.info(f"Baseline model persisted to {model_path}")

        except Exception as e:
            logger.error(f"Baseline model persistence failed: {e}")
            raise DataPreprocessingException(f"Persistence error: {e}")

    @staticmethod
    def load() -> "BaselineModel":
        """Load baseline model from disk."""
        try:
            model_path = os.path.join(config.MODELS_DIR, config.BASELINE_MODEL_FILE)

            with open(model_path, "rb") as f:
                model_data = pickle.load(f)

            baseline = BaselineModel()
            baseline.model = model_data["model"]
            baseline.feature_names = model_data["feature_names"]
            baseline.coefficients = model_data["coefficients"]
            baseline.intercept = model_data["intercept"]

            logger.info(f"Baseline model loaded from {model_path}")
            return baseline

        except Exception as e:
            logger.error(f"Failed to load baseline model: {e}")
            raise DataPreprocessingException(f"Load error: {e}")
