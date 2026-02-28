"""
Training orchestration for Phase A (Offline Training Pipeline).
Coordinates data preprocessing, persona extraction, and baseline model.
"""

import json
import os
from datetime import datetime
from typing import Dict
import numpy as np
import pandas as pd
import config
from data_pipeline import DataPreprocessor
from persona_extraction import PersonaExtractor
from baseline_model import BaselineModel
from utils import get_logger, DataPreprocessingException

logger = get_logger(__name__)


class TrainingOrchestrator:
    """Orchestrates the complete offline training pipeline."""

    @staticmethod
    def execute_training_pipeline(
        training_data: pd.DataFrame,
        n_clusters: int = config.DEFAULT_N_CLUSTERS,
    ) -> Dict:
        """
        Execute complete Phase A training pipeline.

        Steps:
        1. Data preprocessing (encoding + scaling)
        2. Persona extraction (KMeans clustering)
        3. Baseline model training (Logistic Regression)
        4. Artifact persistence

        Args:
            training_data: DataFrame with training data
            n_clusters: Number of clusters for KMeans

        Returns:
            metrics: Training metrics dictionary
        """
        logger.info("=" * 80)
        logger.info("STARTING PHASE A: OFFLINE TRAINING PIPELINE")
        logger.info("=" * 80)

        try:
            # ================================================================
            # STEP 1: DATA PREPROCESSING
            # ================================================================
            logger.info("STEP 1: Data Preprocessing")

            preprocessor = DataPreprocessor()
            X_processed, feature_names = preprocessor.fit_and_transform(training_data)
            y = training_data[config.TARGET_VARIABLE].values

            n_all_features = X_processed.shape[1]

            logger.info(f"✓ Preprocessing complete")
            logger.info(f"  Samples: {X_processed.shape[0]}")
            logger.info(f"  Features: {n_all_features}")

            # ================================================================
            # STEP 2: PERSONA EXTRACTION (UNSUPERVISED)
            # ================================================================
            logger.info("STEP 2: Persona Extraction via KMeans")

            extractor = PersonaExtractor(n_clusters=n_clusters)
            cluster_labels, centroids = extractor.fit(X_processed, feature_names)

            logger.info(f"✓ KMeans clustering complete")
            logger.info(f"  Clusters: {n_clusters}")
            logger.info(f"  Proportions: {extractor.cluster_proportions}")

            # ================================================================
            # STEP 3: ADD CLUSTER FEATURES FOR BASELINE MODEL
            # ================================================================
            logger.info("STEP 3: Augmenting features with cluster labels")

            X_with_clusters = np.hstack(
                [X_processed, np.eye(n_clusters)[cluster_labels]]
            )
            baseline_feature_names = feature_names + [
                f"cluster_{i}" for i in range(n_clusters)
            ]

            logger.info(f"✓ Cluster features added")
            logger.info(f"  Final feature count: {X_with_clusters.shape[1]}")

            # ================================================================
            # STEP 4: BASELINE MODEL TRAINING (SUPERVISED)
            # ================================================================
            logger.info("STEP 4: Baseline Model Training")

            baseline = BaselineModel()
            train_score = baseline.fit(X_with_clusters, y, baseline_feature_names)

            logger.info(f"✓ Baseline model trained")
            logger.info(f"  Training score: {train_score:.4f}")

            # ================================================================
            # STEP 5: PERSISTENCE
            # ================================================================
            logger.info("STEP 5: Persisting Artifacts")

            preprocessor.persist()
            extractor.persist()
            baseline.persist()

            # Persist metadata
            metadata = {
                "schema_version": config.SCHEMA_VERSION,
                "training_timestamp": datetime.utcnow().isoformat(),
                "n_samples": int(X_processed.shape[0]),
                "n_clusters": n_clusters,
                "cluster_proportions": extractor.cluster_proportions,
                "baseline_feature_names": baseline_feature_names,
                "alpha_weights": config.DEFAULT_ALPHA_WEIGHTS,
                "alpha_weight_order": config.ALPHA_WEIGHT_ORDER,
                # Learned model coefficients for transparency and auditability
                "learned_coefficients": baseline.coefficients.tolist(),
                "learned_intercept": float(baseline.intercept),
            }

            metadata_path = os.path.join(config.MODELS_DIR, config.METADATA_FILE)
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

            logger.info(f"✓ Metadata persisted to {metadata_path}")

            # ================================================================
            # TRAINING COMPLETE
            # ================================================================
            logger.info("=" * 80)
            logger.info("PHASE A TRAINING PIPELINE COMPLETE")
            logger.info("=" * 80)

            # Compute cluster distribution for response
            unique, counts = np.unique(cluster_labels, return_counts=True)
            cluster_distribution = {
                int(uid): int(count) for uid, count in zip(unique, counts)
            }

            metrics = {
                "n_samples": int(X_processed.shape[0]),
                "n_features": int(X_processed.shape[1]),
                "n_clusters": n_clusters,
                "cluster_distribution": cluster_distribution,
                "baseline_model_score": float(train_score),
                "schema_version": config.SCHEMA_VERSION,
                "training_timestamp": metadata["training_timestamp"],
            }

            return metrics

        except Exception as e:
            logger.error(f"Training pipeline failed: {e}")
            raise DataPreprocessingException(f"Training error: {e}")
