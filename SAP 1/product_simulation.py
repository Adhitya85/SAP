"""
Product simulation with parameter injection and Monte Carlo sampling (Phase B).
Transforms baseline probabilities using product parameters.
"""

from typing import Dict, Tuple, List
import numpy as np
import config
from utils import get_logger, ParameterValidationException

logger = get_logger(__name__)


class ProductSimulator:
    """Simulates adoption under product parameters."""

    @staticmethod
    def compute_logit_transformation(
        baseline_logits: np.ndarray,
        product_params: Dict[str, float],
        alpha_weights: Dict[str, float] = None,
    ) -> np.ndarray:
        """
        Transform baseline logits using product parameters.

        Transformation formula:
        logit_adjusted = logit_base + Σ(αi * parameter_i)

        Args:
            baseline_logits: Baseline logits (n_agents,)
            product_params: Product parameter dict
            alpha_weights: Alpha weights (if None, use defaults)

        Returns:
            logit_adjusted: Adjusted logits (n_agents,)
        """
        if alpha_weights is None:
            alpha_weights = config.DEFAULT_ALPHA_WEIGHTS

        logger.info("Computing logit transformation from product parameters")

        try:
            # Validate product parameters
            expected_keys = set(config.ALPHA_WEIGHT_ORDER)
            provided_keys = set(product_params.keys())

            if expected_keys != provided_keys:
                raise ParameterValidationException(
                    f"Product parameters must contain exactly: {expected_keys}"
                )

            # Initialize adjustment to zero
            logit_adjustment = np.zeros_like(baseline_logits)

            # Apply each parameter
            for param_name in config.ALPHA_WEIGHT_ORDER:
                alpha = alpha_weights[param_name]
                param_value = product_params[param_name]

                adjustment = alpha * param_value
                logit_adjustment += adjustment

                logger.debug(
                    f"Parameter {param_name}: α={alpha:.3f}, value={param_value:.3f}, adjustment={adjustment:.3f}"
                )

            # Compute adjusted logits
            logit_adjusted = baseline_logits + logit_adjustment

            logger.info(
                f"Logit transformation complete. "
                f"Mean adjustment: {np.mean(logit_adjustment):.4f}, "
                f"Std adjustment: {np.std(logit_adjustment):.4f}"
            )

            return logit_adjusted

        except Exception as e:
            logger.error(f"Logit transformation failed: {e}")
            raise ParameterValidationException(f"Transformation error: {e}")

    @staticmethod
    def logit_to_probability(logits: np.ndarray) -> np.ndarray:
        """
        Transform logits to probabilities using logistic function.

        P = 1 / (1 + exp(-logit))

        Args:
            logits: Logit values (n_agents,)

        Returns:
            probabilities: Clamped probabilities in [MIN, MAX]
        """
        # Compute sigmoid
        probs = 1 / (1 + np.exp(-logits))

        # Clamp to valid range
        probs = np.clip(
            probs,
            config.ADOPTION_PROBABILITY_MIN,
            config.ADOPTION_PROBABILITY_MAX,
        )

        return probs

    @staticmethod
    def run_monte_carlo_simulation(
        adoption_probabilities: np.ndarray,
        agent_clusters: np.ndarray,
        n_iterations: int = config.DEFAULT_MONTE_CARLO_ITERATIONS,
        random_seed: int = config.MONTE_CARLO_RANDOM_SEED,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run Monte Carlo simulation of adoption decisions.

        For each iteration, sample adoption ~ Bernoulli(P_final).

        Args:
            adoption_probabilities: Probability per agent (n_agents,)
            agent_clusters: Cluster assignment per agent (n_agents,)
            n_iterations: Number of MC iterations
            random_seed: Random seed for reproducibility

        Returns:
            adoption_decisions: Binary decisions (n_agents, n_iterations) or (n_agents,)
            adoption_rate_per_iteration: Rate per iteration (n_iterations,)
        """
        np.random.seed(random_seed)

        logger.info(
            f"Running Monte Carlo simulation with {n_iterations} iterations, "
            f"{len(adoption_probabilities)} agents"
        )

        try:
            adoption_decisions = []
            adoption_rate_per_iteration = []

            for iteration in range(n_iterations):
                # Sample adoption decisions ~ Bernoulli(P_final)
                decisions = np.random.binomial(
                    n=1, p=adoption_probabilities, size=len(adoption_probabilities)
                )
                adoption_decisions.append(decisions)

                rate = np.mean(decisions)
                adoption_rate_per_iteration.append(rate)

                if (iteration + 1) % max(1, n_iterations // 10) == 0:
                    logger.debug(
                        f"Iteration {iteration + 1}/{n_iterations}: "
                        f"adoption_rate={rate:.4f}"
                    )

            adoption_decisions = np.array(adoption_decisions).T  # (n_agents, n_iterations)
            adoption_rate_per_iteration = np.array(adoption_rate_per_iteration)

            overall_rate = np.mean(adoption_rate_per_iteration)
            logger.info(
                f"Monte Carlo simulation complete. "
                f"Overall adoption rate: {overall_rate:.4f}, "
                f"Std: {np.std(adoption_rate_per_iteration):.4f}"
            )

            return adoption_decisions, adoption_rate_per_iteration

        except Exception as e:
            logger.error(f"Monte Carlo simulation failed: {e}")
            raise ParameterValidationException(f"Simulation error: {e}")

    @staticmethod
    def compute_statistics(
        adoption_decisions: np.ndarray,
        adoption_rates_per_iteration: np.ndarray,
        agent_clusters: np.ndarray,
        n_clusters: int,
        confidence_level: float = config.CONFIDENCE_INTERVAL_LEVEL,
    ) -> Tuple[float, float, List[float], Dict]:
        """
        Compute aggregated adoption statistics.

        Args:
            adoption_decisions: Binary decisions (n_agents, n_iterations) or (n_agents,)
            adoption_rates_per_iteration: Rate per iteration
            agent_clusters: Cluster assignment
            n_clusters: Number of clusters
            confidence_level: For CI computation (default 0.95)

        Returns:
            overall_rate: Mean adoption rate
            variance: Variance of adoption rates
            confidence_interval: [lower, upper]
            cluster_breakdown: Per-cluster rates and proportions
        """
        logger.info("Computing adoption statistics")

        try:
            # Overall statistics
            overall_rate = np.mean(adoption_rates_per_iteration)
            variance = np.var(adoption_rates_per_iteration)

            # Confidence interval using percentiles
            alpha = 1 - confidence_level
            lower_percentile = (alpha / 2) * 100
            upper_percentile = (1 - alpha / 2) * 100

            confidence_interval = [
                np.percentile(adoption_rates_per_iteration, lower_percentile),
                np.percentile(adoption_rates_per_iteration, upper_percentile),
            ]

            # Per-cluster statistics
            cluster_breakdown = {}
            for cluster_id in range(n_clusters):
                mask = agent_clusters == cluster_id
                if np.sum(mask) > 0:
                    cluster_decisions = adoption_decisions[mask]

                    # If decisions have multiple iterations, average them
                    if len(cluster_decisions.shape) > 1:
                        cluster_rate = np.mean(cluster_decisions)
                    else:
                        cluster_rate = np.mean(cluster_decisions)

                    cluster_proportion = np.sum(mask) / len(agent_clusters)

                    cluster_breakdown[cluster_id] = {
                        "adoption_rate": float(cluster_rate),
                        "population_share": float(cluster_proportion),
                    }

            logger.info(
                f"Statistics computed. Overall rate: {overall_rate:.4f}, "
                f"Variance: {variance:.4f}, CI: [{confidence_interval[0]:.4f}, {confidence_interval[1]:.4f}]"
            )

            return overall_rate, variance, confidence_interval, cluster_breakdown

        except Exception as e:
            logger.error(f"Statistics computation failed: {e}")
            raise ParameterValidationException(f"Statistics error: {e}")
