"""
Example usage and integration tests for the Adoption Simulation System.
Demonstrates both Phase A training and Phase B simulation.
"""

import numpy as np
import pandas as pd
import json
import config
from data_pipeline import DataPreprocessor
from persona_extraction import PersonaExtractor
from baseline_model import BaselineModel
from training import TrainingOrchestrator
from simulation import SimulationOrchestrator
from utils import get_logger

logger = get_logger(__name__)


def generate_synthetic_training_data(n_samples=500):
    """
    Generate synthetic training data for demonstration.

    Args:
        n_samples: Number of training samples

    Returns:
        DataFrame with training data
    """
    logger.info(f"Generating synthetic training data with {n_samples} samples")

    np.random.seed(42)

    data = {
        "age": np.random.uniform(18, 75, n_samples),
        "income": np.random.uniform(20000, 200000, n_samples),
        "education_level": np.random.choice(
            config.VALID_EDUCATION_LEVELS, n_samples
        ),
        "occupation_category": np.random.choice(
            config.VALID_OCCUPATION_CATEGORIES, n_samples
        ),
        "region_type": np.random.choice(config.VALID_REGION_TYPES, n_samples),
        "digital_usage_score": np.random.uniform(0, 1, n_samples),
        "risk_tolerance_score": np.random.uniform(0, 1, n_samples),
        "price_sensitivity_score": np.random.uniform(0, 1, n_samples),
        "trust_score": np.random.uniform(0, 1, n_samples),
        "novelty_openness_score": np.random.uniform(0, 1, n_samples),
        "switching_resistance_score": np.random.uniform(0, 1, n_samples),
        "historical_adoption": np.random.binomial(1, 0.45, n_samples),
    }

    df = pd.DataFrame(data)
    logger.info(f"Generated data shape: {df.shape}")
    return df


def test_phase_a_training():
    """
    Test Phase A: Offline Training Pipeline.

    Steps:
    1. Generate synthetic training data
    2. Run training pipeline
    3. Verify artifacts are persisted
    """
    logger.info("=" * 80)
    logger.info("TEST: PHASE A — OFFLINE TRAINING PIPELINE")
    logger.info("=" * 80)

    try:
        # Generate training data
        training_data = generate_synthetic_training_data(n_samples=500)

        # Execute training
        metrics = TrainingOrchestrator.execute_training_pipeline(
            training_data, n_clusters=4
        )

        # Validate metrics
        assert metrics["n_samples"] == 500
        assert metrics["n_clusters"] == 4
        assert metrics["baseline_model_score"] > 0.5
        assert len(metrics["cluster_distribution"]) == 4

        logger.info("✓ Phase A test PASSED")
        logger.info(f"  Samples: {metrics['n_samples']}")
        logger.info(f"  Features: {metrics['n_features']}")
        logger.info(f"  Clusters: {metrics['n_clusters']}")
        logger.info(f"  Model score: {metrics['baseline_model_score']:.4f}")

        return True

    except Exception as e:
        logger.error(f"✗ Phase A test FAILED: {e}")
        return False


def test_phase_b_simulation():
    """
    Test Phase B: Online Simulation Pipeline.

    Steps:
    1. Load Phase A artifacts
    2. Generate product parameters
    3. Run simulation pipeline
    4. Verify output schema
    """
    logger.info("=" * 80)
    logger.info("TEST: PHASE B — ONLINE SIMULATION PIPELINE")
    logger.info("=" * 80)

    try:
        # Validate artifacts exist
        SimulationOrchestrator.validate_artifacts()

        # Define product parameters
        product_params = {
            "perceived_value_score": 0.75,
            "price_value": 0.4,
            "perceived_risk_score": 0.3,
            "novelty_level": 0.6,
            "marketing_intensity_score": 0.8,
            "onboarding_complexity_score": 0.2,
            "feature_depth_score": 0.7,
            "device_requirement_score": 0.3,
        }

        # Execute simulation
        result = SimulationOrchestrator.execute_simulation_pipeline(
            product_params=product_params,
            synthetic_population_size=10000,  # Smaller for testing
            monte_carlo_iterations=50,
        )

        # Validate output schema
        assert "baseline_adoption_rate" in result
        assert "adjusted_adoption_rate" in result
        assert "adoption_variance" in result
        assert "confidence_interval" in result
        assert "cluster_breakdown" in result
        assert "top_positive_drivers" in result
        assert "top_negative_drivers" in result
        assert "most_sensitive_cluster" in result
        assert "price_sensitivity_curve" in result

        # Validate value ranges
        assert 0 <= result["baseline_adoption_rate"] <= 1
        assert 0 <= result["adjusted_adoption_rate"] <= 1
        assert result["adoption_variance"] >= 0
        assert len(result["confidence_interval"]) == 2
        assert result["confidence_interval"][0] <= result["adjusted_adoption_rate"]
        assert result["adjusted_adoption_rate"] <= result["confidence_interval"][1]

        logger.info("✓ Phase B test PASSED")
        logger.info(f"  Baseline adoption: {result['baseline_adoption_rate']:.4f}")
        logger.info(f"  Adjusted adoption: {result['adjusted_adoption_rate']:.4f}")
        logger.info(f"  Variance: {result['adoption_variance']:.4f}")
        logger.info(f"  CI: [{result['confidence_interval'][0]:.4f}, {result['confidence_interval'][1]:.4f}]")
        logger.info(f"  Top positive drivers: {result['top_positive_drivers']}")
        logger.info(f"  Top negative drivers: {result['top_negative_drivers']}")

        return True

    except Exception as e:
        logger.error(f"✗ Phase B test FAILED: {e}")
        return False


def test_reproducibility():
    """
    Test that simulations are reproducible.

    Run same simulation twice and verify identical results.
    """
    logger.info("=" * 80)
    logger.info("TEST: REPRODUCIBILITY")
    logger.info("=" * 80)

    try:
        product_params = {
            "perceived_value_score": 0.75,
            "price_value": 0.4,
            "perceived_risk_score": 0.3,
            "novelty_level": 0.6,
            "marketing_intensity_score": 0.8,
            "onboarding_complexity_score": 0.2,
            "feature_depth_score": 0.7,
            "device_requirement_score": 0.3,
        }

        # Run two simulations
        result1 = SimulationOrchestrator.execute_simulation_pipeline(
            product_params=product_params,
            synthetic_population_size=5000,
            monte_carlo_iterations=25,
        )

        result2 = SimulationOrchestrator.execute_simulation_pipeline(
            product_params=product_params,
            synthetic_population_size=5000,
            monte_carlo_iterations=25,
        )

        # Compare results (should be identical due to fixed seeds)
        assert result1["baseline_adoption_rate"] == result2["baseline_adoption_rate"]
        assert result1["adjusted_adoption_rate"] == result2["adjusted_adoption_rate"]

        logger.info("✓ Reproducibility test PASSED")
        logger.info(f"  Run 1 adoption: {result1['adjusted_adoption_rate']:.4f}")
        logger.info(f"  Run 2 adoption: {result2['adjusted_adoption_rate']:.4f}")

        return True

    except Exception as e:
        logger.error(f"✗ Reproducibility test FAILED: {e}")
        return False


def test_sensitivity_to_parameters():
    """
    Test that changes in product parameters affect adoption rates.

    Vary one parameter and verify adoption rate changes.
    """
    logger.info("=" * 80)
    logger.info("TEST: SENSITIVITY TO PRODUCT PARAMETERS")
    logger.info("=" * 80)

    try:
        base_params = {
            "perceived_value_score": 0.5,
            "price_value": 0.5,
            "perceived_risk_score": 0.5,
            "novelty_level": 0.5,
            "marketing_intensity_score": 0.5,
            "onboarding_complexity_score": 0.5,
            "feature_depth_score": 0.5,
            "device_requirement_score": 0.5,
        }

        # Test 1: Increase perceived value
        params_high_value = base_params.copy()
        params_high_value["perceived_value_score"] = 0.9

        result_base = SimulationOrchestrator.execute_simulation_pipeline(
            product_params=base_params,
            synthetic_population_size=5000,
            monte_carlo_iterations=25,
        )

        result_high_value = SimulationOrchestrator.execute_simulation_pipeline(
            product_params=params_high_value,
            synthetic_population_size=5000,
            monte_carlo_iterations=25,
        )

        # Higher perceived value should increase adoption
        assert (
            result_high_value["adjusted_adoption_rate"]
            > result_base["adjusted_adoption_rate"]
        )

        logger.info("✓ Sensitivity test PASSED")
        logger.info(f"  Base adoption: {result_base['adjusted_adoption_rate']:.4f}")
        logger.info(f"  High value adoption: {result_high_value['adjusted_adoption_rate']:.4f}")

        return True

    except Exception as e:
        logger.error(f"✗ Sensitivity test FAILED: {e}")
        return False


def run_all_tests():
    """Run all integration tests."""
    logger.info("\n\n")
    logger.info("╔" + "=" * 78 + "╗")
    logger.info("║ RUNNING INTEGRATION TEST SUITE                                              ║")
    logger.info("╚" + "=" * 78 + "╝")

    results = {}

    # Test Phase A
    results["Phase A Training"] = test_phase_a_training()

    # Test Phase B
    results["Phase B Simulation"] = test_phase_b_simulation()

    # Test reproducibility
    results["Reproducibility"] = test_reproducibility()

    # Test sensitivity
    results["Sensitivity"] = test_sensitivity_to_parameters()

    # Summary
    logger.info("\n\n")
    logger.info("╔" + "=" * 78 + "╗")
    logger.info("║ TEST SUMMARY                                                                ║")
    logger.info("╚" + "=" * 78 + "╝")

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        logger.info(f"{status} — {test_name}")

    logger.info(f"\n{passed}/{total} tests passed")

    return all(results.values())


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
