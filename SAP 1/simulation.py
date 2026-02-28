"""
Simulation orchestration for Phase B (Online Simulation Pipeline).
Coordinates synthetic population, product injection, and Monte Carlo.
"""

import json
import os
from typing import Dict, List
import numpy as np
import pandas as pd
import config
from data_pipeline import DataPreprocessor
from persona_extraction import PersonaExtractor
from baseline_model import BaselineModel
from synthetic_population import SyntheticPopulationGenerator
from product_simulation import ProductSimulator
from sensitivity_analysis import SensitivityAnalyzer
from utils import (
    get_logger,
    ModelNotTrainedException,
    FeatureMismatchException,
    ArtifactLoadException,
)

logger = get_logger(__name__)


class SimulationOrchestrator:
    """Orchestrates the complete online simulation pipeline."""

    @staticmethod
    def validate_artifacts() -> bool:
        """Check that all Phase A artifacts exist."""
        required_files = [
            os.path.join(config.MODELS_DIR, config.PERSONA_MODEL_FILE),
            os.path.join(config.MODELS_DIR, config.BASELINE_MODEL_FILE),
            os.path.join(config.MODELS_DIR, config.SCALER_FILE),
            os.path.join(config.MODELS_DIR, config.ENCODER_FILE),
            os.path.join(config.MODELS_DIR, config.METADATA_FILE),
        ]

        missing = [f for f in required_files if not os.path.exists(f)]

        if missing:
            raise ModelNotTrainedException(
                f"Model not trained. Missing artifacts: {missing}"
            )

        logger.info("✓ All required artifacts found")
        return True

    @staticmethod
    def load_artifacts() -> Dict:
        """
        Load all Phase A artifacts.

        Returns:
            artifacts: Dictionary with loaded models and metadata
        """
        logger.info("Loading Phase A artifacts")

        try:
            # Load models
            persona_extractor = PersonaExtractor.load()
            baseline_model = BaselineModel.load()
            preprocessor = DataPreprocessor.load()

            # Load metadata
            metadata_path = os.path.join(config.MODELS_DIR, config.METADATA_FILE)
            with open(metadata_path, "r") as f:
                metadata = json.load(f)

            logger.info("✓ All artifacts loaded successfully")

            artifacts = {
                "persona_extractor": persona_extractor,
                "baseline_model": baseline_model,
                "preprocessor": preprocessor,
                "metadata": metadata,
            }

            return artifacts

        except Exception as e:
            logger.error(f"Failed to load artifacts: {e}")
            raise ArtifactLoadException(f"Load error: {e}")

    @staticmethod
    def execute_simulation_pipeline(
        product_params: Dict[str, float],
        synthetic_population_size: int = config.DEFAULT_SYNTHETIC_POPULATION_SIZE,
        monte_carlo_iterations: int = config.DEFAULT_MONTE_CARLO_ITERATIONS,
        alpha_weights: Dict[str, float] = None,
        population_attributes: Dict = None,
    ) -> Dict:
        """
        Execute complete Phase B simulation pipeline.

        Steps:
        1. Validate artifacts
        2. Load artifacts
        3. Generate synthetic population
        4. Compute baseline predictions
        5. Apply product parameters
        6. Run Monte Carlo simulation
        7. Sensitivity analysis
        8. Format output

        Args:
            product_params: Product A parameters
            synthetic_population_size: Number of synthetic agents
            monte_carlo_iterations: Number of MC runs
            alpha_weights: Custom alpha weights (if None, use defaults)
            population_attributes: Population profile attributes (optional)

        Returns:
            simulation_result: Structured output
        """
        logger.info("=" * 80)
        logger.info("STARTING PHASE B: ONLINE SIMULATION PIPELINE")
        logger.info("=" * 80)

        if population_attributes:
            logger.info("POPULATION PROFILE:")
            logger.info(f"  Digital Usage: {population_attributes.get('population_avg_digital_usage', 'N/A')}")
            logger.info(f"  Risk Tolerance: {population_attributes.get('population_avg_risk_tolerance', 'N/A')}")
            logger.info(f"  Tech Proficiency: {population_attributes.get('population_avg_tech_proficiency', 'N/A')}")
            logger.info(f"  Adoption Speed: {population_attributes.get('population_avg_adoption_speed', 'N/A')}")
            logger.info(f"  Loyalty: {population_attributes.get('population_avg_loyalty', 'N/A')}")

        try:
            # ================================================================
            # STEP 1: VALIDATE ARTIFACTS
            # ================================================================
            logger.info("STEP 1: Validating Phase A Artifacts")

            SimulationOrchestrator.validate_artifacts()

            # ================================================================
            # STEP 2: LOAD ARTIFACTS
            # ================================================================
            logger.info("STEP 2: Loading Phase A Artifacts")

            artifacts = SimulationOrchestrator.load_artifacts()
            persona_extractor = artifacts["persona_extractor"]
            baseline_model = artifacts["baseline_model"]
            metadata = artifacts["metadata"]

            n_clusters = metadata["n_clusters"]
            cluster_proportions = metadata["cluster_proportions"]

            if alpha_weights is None:
                alpha_weights = metadata["alpha_weights"]

            logger.info(f"✓ Artifacts loaded")
            logger.info(f"  Clusters: {n_clusters}")
            logger.info(f"  Schema version: {metadata['schema_version']}")

            # ================================================================
            # STEP 3: GENERATE SYNTHETIC POPULATION
            # ================================================================
            logger.info("STEP 3: Generating Synthetic Population")

            X_synthetic, agent_clusters = SyntheticPopulationGenerator.generate(
                cluster_centroids=persona_extractor.cluster_centroids,
                cluster_proportions=persona_extractor.cluster_proportions,
                cluster_feature_variances=persona_extractor.cluster_feature_variances,
                n_agents=synthetic_population_size,
                feature_names=persona_extractor.feature_names,
            )

            logger.info(f"✓ Synthetic population generated")
            logger.info(f"  Agents: {X_synthetic.shape[0]}")

            # ================================================================
            # STEP 4: ADD CLUSTER FEATURES FOR BASELINE PREDICTION
            # ================================================================
            logger.info("STEP 4: Adding cluster features")

            X_with_clusters = SyntheticPopulationGenerator.add_cluster_features(
                X_synthetic, agent_clusters, n_clusters
            )

            logger.info(f"✓ Cluster features added")

            # ================================================================
            # STEP 5: COMPUTE BASELINE PREDICTIONS
            # ================================================================
            logger.info("STEP 5: Computing baseline predictions")

            P_base = baseline_model.predict_proba(X_with_clusters)
            logit_base = baseline_model.get_baseline_logit(X_with_clusters)

            baseline_adoption_rate = np.mean(P_base)
            logger.info(f"✓ Baseline predictions computed")
            logger.info(f"  Baseline adoption rate: {baseline_adoption_rate:.4f}")

            # ================================================================
            # STEP 6: APPLY PRODUCT PARAMETERS (LOGIT TRANSFORMATION)
            # ================================================================
            logger.info("STEP 6: Applying product parameters")

            logit_adjusted = ProductSimulator.compute_logit_transformation(
                logit_base, product_params, alpha_weights
            )

            P_final = ProductSimulator.logit_to_probability(logit_adjusted)

            logger.info(f"✓ Product parameters applied")
            logger.info(f"  Mean adjusted probability: {np.mean(P_final):.4f}")

            # ================================================================
            # STEP 7: MONTE CARLO SIMULATION
            # ================================================================
            logger.info("STEP 7: Running Monte Carlo simulation")

            adoption_decisions, adoption_rates_per_iteration = (
                ProductSimulator.run_monte_carlo_simulation(
                    P_final, agent_clusters, n_iterations=monte_carlo_iterations
                )
            )

            logger.info(f"✓ Monte Carlo simulation complete")
            logger.info(
                f"  Iterations: {monte_carlo_iterations}, "
                f"Mean rate: {np.mean(adoption_rates_per_iteration):.4f}"
            )

            # ================================================================
            # STEP 8: COMPUTE STATISTICS
            # ================================================================
            logger.info("STEP 8: Computing adoption statistics")

            (
                adjusted_adoption_rate,
                adoption_variance,
                confidence_interval,
                cluster_breakdown,
            ) = ProductSimulator.compute_statistics(
                adoption_decisions, adoption_rates_per_iteration, agent_clusters, n_clusters
            )

            logger.info(f"✓ Statistics computed")
            logger.info(f"  Adoption rate: {adjusted_adoption_rate:.4f}")
            logger.info(f"  Variance: {adoption_variance:.4f}")
            logger.info(f"  CI: [{confidence_interval[0]:.4f}, {confidence_interval[1]:.4f}]")

            # ================================================================
            # STEP 9: SENSITIVITY ANALYSIS
            # ================================================================
            logger.info("STEP 9: Performing sensitivity analysis")

            top_positive, top_negative, most_sensitive_cluster = (
                SensitivityAnalyzer.analyze(
                    logit_base,
                    product_params,
                    P_base,
                    agent_clusters,
                    n_clusters,
                    alpha_weights,
                )
            )

            logger.info(f"✓ Sensitivity analysis complete")
            logger.info(f"  Top positive drivers: {top_positive}")
            logger.info(f"  Top negative drivers: {top_negative}")
            logger.info(f"  Most sensitive cluster: {most_sensitive_cluster}")

            # ================================================================
            # STEP 10: PRICE ELASTICITY CURVE
            # ================================================================
            logger.info("STEP 10: Computing price elasticity curve")

            price_curve = SensitivityAnalyzer.price_elasticity_curve(
                logit_base, product_params, agent_clusters, n_clusters, alpha_weights
            )

            logger.info(f"✓ Price elasticity curve computed")

            # ================================================================
            # STEP 11: FORMAT OUTPUT
            # ================================================================
            logger.info("STEP 11: Formatting output")

            # Format cluster breakdown for response
            cluster_breakdown_response = [
                {
                    "cluster_id": cluster_id,
                    "adoption_rate": data["adoption_rate"],
                    "population_share": data["population_share"],
                }
                for cluster_id, data in cluster_breakdown.items()
            ]

            # Build response
            simulation_result = {
                "baseline_adoption_rate": float(baseline_adoption_rate),
                "adjusted_adoption_rate": float(adjusted_adoption_rate),
                "adoption_variance": float(adoption_variance),
                "confidence_interval": [
                    float(confidence_interval[0]),
                    float(confidence_interval[1]),
                ],
                "cluster_breakdown": cluster_breakdown_response,
                "top_positive_drivers": top_positive,
                "top_negative_drivers": top_negative,
                "most_sensitive_cluster": int(most_sensitive_cluster),
                "price_sensitivity_curve": price_curve,
            }

            # ================================================================
            # SIMULATION COMPLETE
            # ================================================================
            logger.info("=" * 80)
            logger.info("PHASE B SIMULATION PIPELINE COMPLETE")
            logger.info("=" * 80)

            return simulation_result

        except ModelNotTrainedException as e:
            logger.error(f"Model not trained: {e}")
            raise
        except Exception as e:
            logger.error(f"Simulation pipeline failed: {e}")
            raise
