"""
Synthetic population generation (Phase B, ONLINE SIMULATION).
Generates synthetic agents from stored cluster centroids.
"""

from typing import Tuple, List
import numpy as np
import pandas as pd
import config
from utils import get_logger, DataPreprocessingException

logger = get_logger(__name__)


class SyntheticPopulationGenerator:
    """Generates synthetic agents from cluster centroids."""

    @staticmethod
    def generate(
        cluster_centroids: np.ndarray,
        cluster_proportions: dict,
        cluster_feature_variances: dict,
        n_agents: int,
        feature_names: List[str],
        random_seed: int = config.SYNTHETIC_GENERATION_RANDOM_SEED,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic agents using stored cluster centroids.

        Args:
            cluster_centroids: Centroid positions (n_clusters, n_features)
            cluster_proportions: Proportion of agents per cluster
            cluster_feature_variances: Variance per cluster (for Gaussian sampling)
            n_agents: Total number of synthetic agents to generate
            feature_names: Names of features
            random_seed: Random seed for reproducibility

        Returns:
            X_synthetic: Synthetic feature matrix (n_agents, n_features)
            agent_clusters: Cluster assignment per agent
        """
        np.random.seed(random_seed)
        logger.info(
            f"Generating {n_agents} synthetic agents from {len(cluster_proportions)} clusters"
        )

        try:
            n_clusters = len(cluster_centroids)
            n_features = cluster_centroids.shape[1]

            X_synthetic_list = []
            agent_clusters_list = []

            for cluster_id in range(n_clusters):
                # Allocate agents proportionally
                proportion = cluster_proportions.get(cluster_id, 1 / n_clusters)
                n_agents_in_cluster = int(np.round(n_agents * proportion))

                # Use cluster centroid as mean
                mean = cluster_centroids[cluster_id]

                # Use stored variance for std deviation
                variances = cluster_feature_variances.get(
                    cluster_id, np.ones(n_features)
                )
                std = np.sqrt(variances + 1e-6)  # Add small epsilon for stability

                # Sample from multivariate Gaussian
                X_cluster = np.random.normal(
                    loc=mean, scale=std, size=(n_agents_in_cluster, n_features)
                )

                # Clamp bounded features to [0, 1] if they are scores
                # This is a heuristic - features in encoded space may represent scores
                bounded_feature_indices = []
                for i, fname in enumerate(feature_names):
                    if "score" in fname.lower() or fname in config.BEHAVIORAL_FEATURES:
                        bounded_feature_indices.append(i)

                for idx in bounded_feature_indices:
                    X_cluster[:, idx] = np.clip(X_cluster[:, idx], 0, 1)

                X_synthetic_list.append(X_cluster)
                agent_clusters_list.extend([cluster_id] * n_agents_in_cluster)

            # Combine all clusters
            X_synthetic = np.vstack(X_synthetic_list)
            agent_clusters = np.array(agent_clusters_list)

            logger.info(
                f"Synthetic population generation complete. "
                f"Generated {len(agent_clusters)} agents, shape: {X_synthetic.shape}"
            )

            return X_synthetic, agent_clusters

        except Exception as e:
            logger.error(f"Synthetic population generation failed: {e}")
            raise DataPreprocessingException(f"Generation error: {e}")

    @staticmethod
    def add_cluster_features(
        X: np.ndarray, agent_clusters: np.ndarray, n_clusters: int
    ) -> np.ndarray:
        """
        Add one-hot encoded cluster labels to feature matrix.

        Args:
            X: Feature matrix (n_agents, n_features)
            agent_clusters: Cluster assignment per agent
            n_clusters: Total number of clusters

        Returns:
            X_with_clusters: Feature matrix with cluster features appended
        """
        # One-hot encode clusters
        cluster_one_hot = np.eye(n_clusters)[agent_clusters]

        # Append to feature matrix
        X_with_clusters = np.hstack([X, cluster_one_hot])

        logger.info(
            f"Added cluster features. New shape: {X_with_clusters.shape}"
        )

        return X_with_clusters
