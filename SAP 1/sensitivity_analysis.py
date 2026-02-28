"""
Sensitivity analysis module for identifying key adoption drivers.
One-at-a-time parameter perturbation.
"""

from typing import Dict, List, Tuple
import numpy as np
import config
from product_simulation import ProductSimulator
from utils import get_logger

logger = get_logger(__name__)


class SensitivityAnalyzer:
    """Performs one-at-a-time parameter sensitivity analysis."""

    @staticmethod
    def analyze(
        baseline_logits: np.ndarray,
        product_params: Dict[str, float],
        adoption_probabilities_baseline: np.ndarray,
        agent_clusters: np.ndarray,
        n_clusters: int,
        alpha_weights: Dict[str, float] = None,
        delta: float = config.SENSITIVITY_ANALYSIS_DELTA,
    ) -> Tuple[List[str], List[str], int]:
        """
        Perform one-at-a-time parameter perturbation.

        For each parameter:
        1. Increase value by delta
        2. Recompute adoption rate
        3. Measure change

        Args:
            baseline_logits: Baseline logits for all agents
            product_params: Current product parameters
            adoption_probabilities_baseline: Baseline adoption probabilities
            agent_clusters: Cluster assignment
            n_clusters: Number of clusters
            alpha_weights: Alpha weights
            delta: Perturbation magnitude (0.05 = 5%)

        Returns:
            top_positive_drivers: Top 3 parameters that increase adoption
            top_negative_drivers: Top 3 parameters that decrease adoption
            most_sensitive_cluster: Cluster most affected by parameters
        """
        if alpha_weights is None:
            alpha_weights = config.DEFAULT_ALPHA_WEIGHTS

        logger.info("Starting sensitivity analysis")

        try:
            parameter_impacts = {}

            # Baseline rate
            baseline_rate, _, _, baseline_cluster_breakdown = (
                ProductSimulator.compute_statistics(
                    adoption_probabilities_baseline[:, np.newaxis],
                    adoption_probabilities_baseline * 1.0,  # Dummy
                    agent_clusters,
                    n_clusters,
                )
            )

            logger.debug(f"Baseline adoption rate: {baseline_rate:.4f}")

            # Perturb each parameter
            for param_name in config.ALPHA_WEIGHT_ORDER:
                # Create perturbed parameters
                params_perturbed = product_params.copy()
                params_perturbed[param_name] = min(
                    1.0, product_params[param_name] + delta
                )

                # Recompute adoption with perturbed parameter
                logit_adjusted = ProductSimulator.compute_logit_transformation(
                    baseline_logits, params_perturbed, alpha_weights
                )
                probs_perturbed = ProductSimulator.logit_to_probability(logit_adjusted)

                perturbed_rate, _, _, _ = ProductSimulator.compute_statistics(
                    probs_perturbed[:, np.newaxis],
                    probs_perturbed * 1.0,  # Dummy
                    agent_clusters,
                    n_clusters,
                )

                # Measure impact
                impact = perturbed_rate - baseline_rate

                parameter_impacts[param_name] = {
                    "impact": impact,
                    "perturbed_rate": perturbed_rate,
                    "delta": delta,
                }

                logger.debug(
                    f"Parameter {param_name}: impact={impact:.4f}, "
                    f"perturbed_rate={perturbed_rate:.4f}"
                )

            # Identify top drivers
            sorted_params = sorted(
                parameter_impacts.items(),
                key=lambda x: x[1]["impact"],
                reverse=True,
            )

            top_positive = [
                name for name, data in sorted_params[: config.TOP_DRIVERS_COUNT]
                if data["impact"] > 0
            ]
            top_negative = [
                name
                for name, data in sorted_params[-config.TOP_DRIVERS_COUNT :]
                if data["impact"] < 0
            ]

            # Identify most sensitive cluster
            cluster_impacts = {}
            for cluster_id in range(n_clusters):
                mask = agent_clusters == cluster_id
                if np.sum(mask) > 0:
                    mean_sensitivity = np.mean(
                        [
                            abs(data["impact"])
                            for data in parameter_impacts.values()
                        ]
                    )
                    cluster_impacts[cluster_id] = mean_sensitivity

            most_sensitive_cluster = max(
                cluster_impacts, key=cluster_impacts.get
            ) if cluster_impacts else 0

            logger.info(
                f"Sensitivity analysis complete. "
                f"Top positive drivers: {top_positive}, "
                f"Top negative drivers: {top_negative}, "
                f"Most sensitive cluster: {most_sensitive_cluster}"
            )

            return top_positive, top_negative, most_sensitive_cluster

        except Exception as e:
            logger.error(f"Sensitivity analysis failed: {e}")
            raise

    @staticmethod
    def price_elasticity_curve(
        baseline_logits: np.ndarray,
        product_params: Dict[str, float],
        agent_clusters: np.ndarray,
        n_clusters: int,
        alpha_weights: Dict[str, float] = None,
        price_points: List[float] = None,
    ) -> List[Dict]:
        """
        Compute adoption rate across price range.

        Args:
            baseline_logits: Baseline logits
            product_params: Base product parameters
            agent_clusters: Cluster assignment
            n_clusters: Number of clusters
            alpha_weights: Alpha weights
            price_points: Price values to test (0-1 scale)

        Returns:
            curve: List of {price, adoption} dicts
        """
        if price_points is None:
            price_points = config.PRICE_CURVE_POINTS
        if alpha_weights is None:
            alpha_weights = config.DEFAULT_ALPHA_WEIGHTS

        logger.info(f"Computing price elasticity curve over {len(price_points)} points")

        try:
            curve = []

            for price in sorted(price_points):
                params_at_price = product_params.copy()
                params_at_price["price_value"] = price

                logit_adjusted = ProductSimulator.compute_logit_transformation(
                    baseline_logits, params_at_price, alpha_weights
                )
                probs = ProductSimulator.logit_to_probability(logit_adjusted)

                adoption_rate = np.mean(probs)

                curve.append({"price": float(price), "adoption": float(adoption_rate)})

                logger.debug(f"Price {price:.2f}: adoption {adoption_rate:.4f}")

            logger.info("Price elasticity curve computed")
            return curve

        except Exception as e:
            logger.error(f"Price elasticity curve computation failed: {e}")
            raise
