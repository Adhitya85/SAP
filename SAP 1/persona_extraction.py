"""
Persona extraction via KMeans clustering (Phase A, UNSUPERVISED).
Identifies statistically distinct consumer archetypes.
"""

import pickle
import os
from typing import Tuple, List, Dict
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import config
from utils import get_logger, DataPreprocessingException

logger = get_logger(__name__)


class PersonaExtractor:
    """KMeans-based persona/cluster identification."""

    def __init__(self, n_clusters: int = config.DEFAULT_N_CLUSTERS):
        self.n_clusters = n_clusters
        self.kmeans: KMeans = None
        self.cluster_centroids: np.ndarray = None
        self.cluster_labels: np.ndarray = None
        self.cluster_proportions: Dict[int, float] = None
        self.cluster_feature_variances: Dict[int, np.ndarray] = None
        self.feature_names: List[str] = None

    def fit(
        self, X: np.ndarray, feature_names: List[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit KMeans on demographic + behavioral features.
        Do NOT include target variable.

        Args:
            X: Feature matrix (n_samples, n_features)
            feature_names: List of feature names

        Returns:
            cluster_labels: Cluster assignment per sample
            cluster_centroids: Centroid positions
        """
        logger.info(f"Fitting KMeans with k={self.n_clusters} on {X.shape[0]} samples")

        try:
            self.feature_names = feature_names
            self.kmeans = KMeans(
                n_clusters=self.n_clusters,
                random_state=config.KMEANS_RANDOM_STATE,
                n_init=10,
            )
            self.cluster_labels = self.kmeans.fit_predict(X)
            self.cluster_centroids = self.kmeans.cluster_centers_

            # Compute cluster proportions
            unique, counts = np.unique(self.cluster_labels, return_counts=True)
            self.cluster_proportions = {
                int(uid): float(count / len(self.cluster_labels))
                for uid, count in zip(unique, counts)
            }

            logger.info(f"Cluster proportions: {self.cluster_proportions}")

            # Compute per-cluster feature variances
            self.cluster_feature_variances = {}
            for cluster_id in range(self.n_clusters):
                mask = self.cluster_labels == cluster_id
                if np.sum(mask) > 0:
                    self.cluster_feature_variances[cluster_id] = np.var(
                        X[mask], axis=0
                    )
                else:
                    self.cluster_feature_variances[cluster_id] = np.ones(X.shape[1])

            logger.info(f"KMeans fit complete. Inertia: {self.kmeans.inertia_:.4f}")

            return self.cluster_labels, self.cluster_centroids

        except Exception as e:
            logger.error(f"KMeans fitting failed: {e}")
            raise DataPreprocessingException(f"Persona extraction error: {e}")

    def persist(self) -> None:
        """Save persona model artifacts to disk."""
        try:
            os.makedirs(config.MODELS_DIR, exist_ok=True)

            model_data = {
                "kmeans": self.kmeans,
                "cluster_centroids": self.cluster_centroids,
                "cluster_labels": self.cluster_labels,
                "cluster_proportions": self.cluster_proportions,
                "cluster_feature_variances": self.cluster_feature_variances,
                "feature_names": self.feature_names,
                "n_clusters": self.n_clusters,
            }

            model_path = os.path.join(config.MODELS_DIR, config.PERSONA_MODEL_FILE)
            with open(model_path, "wb") as f:
                pickle.dump(model_data, f)

            logger.info(f"Persona model persisted to {model_path}")

        except Exception as e:
            logger.error(f"Persona model persistence failed: {e}")
            raise DataPreprocessingException(f"Persistence error: {e}")

    @staticmethod
    def load() -> "PersonaExtractor":
        """Load persona model from disk."""
        try:
            model_path = os.path.join(config.MODELS_DIR, config.PERSONA_MODEL_FILE)

            with open(model_path, "rb") as f:
                model_data = pickle.load(f)

            extractor = PersonaExtractor(n_clusters=model_data["n_clusters"])
            extractor.kmeans = model_data["kmeans"]
            extractor.cluster_centroids = model_data["cluster_centroids"]
            extractor.cluster_labels = model_data["cluster_labels"]
            extractor.cluster_proportions = model_data["cluster_proportions"]
            extractor.cluster_feature_variances = model_data["cluster_feature_variances"]
            extractor.feature_names = model_data["feature_names"]

            logger.info(f"Persona model loaded from {model_path}")
            return extractor

        except Exception as e:
            logger.error(f"Failed to load persona model: {e}")
            raise DataPreprocessingException(f"Load error: {e}")
