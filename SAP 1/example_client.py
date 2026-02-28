"""
Example API client for testing the Adoption Simulation Backend.
Demonstrates POST /train, POST /simulate, and GET /model-metadata endpoints.
"""

import requests
import json
import numpy as np
import pandas as pd
from typing import Dict, List

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_URL = "http://localhost:8000"
HEALTH_ENDPOINT = f"{BASE_URL}/health"
TRAIN_ENDPOINT = f"{BASE_URL}/train"
SIMULATE_ENDPOINT = f"{BASE_URL}/simulate"
METADATA_ENDPOINT = f"{BASE_URL}/model-metadata"

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def generate_training_data(n_samples: int = 500) -> Dict:
    """Generate synthetic training data."""
    np.random.seed(42)

    education_levels = ["high_school", "bachelors", "masters", "phd"]
    occupation_categories = ["student", "employed", "entrepreneur", "retired"]
    region_types = ["urban", "semi-urban", "rural"]

    data = []
    for _ in range(n_samples):
        data.append(
            {
                "age": float(np.random.uniform(18, 75)),
                "income": float(np.random.uniform(20000, 200000)),
                "education_level": np.random.choice(education_levels),
                "occupation_category": np.random.choice(occupation_categories),
                "region_type": np.random.choice(region_types),
                "digital_usage_score": float(np.random.uniform(0, 1)),
                "risk_tolerance_score": float(np.random.uniform(0, 1)),
                "price_sensitivity_score": float(np.random.uniform(0, 1)),
                "trust_score": float(np.random.uniform(0, 1)),
                "novelty_openness_score": float(np.random.uniform(0, 1)),
                "switching_resistance_score": float(np.random.uniform(0, 1)),
                "historical_adoption": int(np.random.binomial(1, 0.45)),
            }
        )

    return {"data": data, "n_clusters": 4}


def check_server_health() -> bool:
    """Check if server is running."""
    try:
        response = requests.get(HEALTH_ENDPOINT, timeout=2)
        return response.status_code == 200
    except:
        return False


def train_model(training_data: Dict) -> Dict:
    """
    Call POST /train endpoint.

    Args:
        training_data: Dict with 'data' and 'n_clusters'

    Returns:
        Response JSON
    """
    print("\n" + "=" * 80)
    print("CALLING: POST /train")
    print("=" * 80)
    print(f"Samples: {len(training_data['data'])}")
    print(f"Clusters: {training_data['n_clusters']}")

    try:
        response = requests.post(
            TRAIN_ENDPOINT, json=training_data, timeout=30
        )
        response.raise_for_status()

        result = response.json()
        print("\n✓ Training successful!")
        print(json.dumps(result, indent=2))

        return result

    except requests.exceptions.RequestException as e:
        print(f"\n✗ Training failed: {e}")
        if hasattr(e.response, "text"):
            print(f"Response: {e.response.text}")
        return None


def simulate_product(
    product_params: Dict,
    population_size: int = 50000,
    mc_iterations: int = 100,
    custom_alpha_weights: Dict = None,
) -> Dict:
    """
    Call POST /simulate endpoint.

    Args:
        product_params: Product parameters
        population_size: Synthetic population size
        mc_iterations: Monte Carlo iterations
        custom_alpha_weights: Optional custom alpha weights

    Returns:
        Response JSON
    """
    print("\n" + "=" * 80)
    print("CALLING: POST /simulate")
    print("=" * 80)
    print(f"Population: {population_size}")
    print(f"MC Iterations: {mc_iterations}")
    print(f"Product Parameters:")
    for k, v in product_params.items():
        print(f"  {k}: {v:.2f}")

    request_body = {
        "product_parameters": product_params,
        "synthetic_population_size": population_size,
        "monte_carlo_iterations": mc_iterations,
    }

    if custom_alpha_weights:
        request_body["alpha_weights"] = custom_alpha_weights

    try:
        response = requests.post(
            SIMULATE_ENDPOINT, json=request_body, timeout=60
        )
        response.raise_for_status()

        result = response.json()
        print("\n✓ Simulation successful!")
        print("\nRESULTS:")
        print(f"  Baseline adoption rate: {result['baseline_adoption_rate']:.4f}")
        print(f"  Adjusted adoption rate: {result['adjusted_adoption_rate']:.4f}")
        print(
            f"  Confidence interval: [{result['confidence_interval'][0]:.4f}, {result['confidence_interval'][1]:.4f}]"
        )
        print(f"  Adoption variance: {result['adoption_variance']:.4f}")
        print(f"  Top positive drivers: {result['top_positive_drivers']}")
        print(f"  Top negative drivers: {result['top_negative_drivers']}")
        print(f"  Most sensitive cluster: {result['most_sensitive_cluster']}")

        print("\n  Cluster Breakdown:")
        for cluster in result["cluster_breakdown"]:
            print(
                f"    Cluster {cluster['cluster_id']}: "
                f"adoption={cluster['adoption_rate']:.4f}, "
                f"share={cluster['population_share']:.4f}"
            )

        print("\n  Price Sensitivity Curve:")
        for point in result["price_sensitivity_curve"]:
            print(f"    Price {point['price']:.2f}: adoption={point['adoption']:.4f}")

        return result

    except requests.exceptions.RequestException as e:
        print(f"\n✗ Simulation failed: {e}")
        if hasattr(e.response, "text"):
            print(f"Response: {e.response.text}")
        return None


def get_model_metadata() -> Dict:
    """
    Call GET /model-metadata endpoint.

    Returns:
        Response JSON
    """
    print("\n" + "=" * 80)
    print("CALLING: GET /model-metadata")
    print("=" * 80)

    try:
        response = requests.get(METADATA_ENDPOINT, timeout=5)
        response.raise_for_status()

        result = response.json()
        print("\n✓ Metadata retrieved!")
        print(f"\nModel Status: {result['model_status']}")

        if result["model_status"] == "trained":
            print(f"Training timestamp: {result['training_timestamp']}")
            print(f"Cluster count: {result['cluster_count']}")
            print(f"Features: {len(result['feature_list'])} total")
            print(f"Schema version: {result['schema_version']}")

            print(f"\nAlpha Weights:")
            for param, weight in result["alpha_weights"].items():
                print(f"  {param}: {weight:.3f}")

        return result

    except requests.exceptions.RequestException as e:
        print(f"\n✗ Metadata fetch failed: {e}")
        return None


def run_example_workflow():
    """Complete example workflow."""
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║ PERSONA-BASED ADOPTION SIMULATION — API CLIENT EXAMPLE                 ║")
    print("╚" + "=" * 78 + "╝")

    # Check server
    print("\nChecking server health...")
    if not check_server_health():
        print("✗ Server is not running. Start it with: python main.py")
        return

    print("✓ Server is running")

    # Get initial metadata
    print("\n1. Check initial model status")
    get_model_metadata()

    # Generate training data
    print("\n2. Generate synthetic training data")
    training_data = generate_training_data(n_samples=500)

    # Train model (Phase A)
    print("\n3. Execute Phase A: Train on historical data")
    train_result = train_model(training_data)
    if not train_result:
        return

    # Get updated metadata
    print("\n4. Check updated model metadata")
    get_model_metadata()

    # Define product parameters
    print("\n5. Define Product A parameters")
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

    # Simulate (Phase B)
    print("\n6. Execute Phase B: Simulate adoption for Product A")
    simulate_result = simulate_product(
        product_params,
        population_size=10000,  # smaller for demo
        mc_iterations=50,  # smaller for demo
    )

    # Test alternative product parameters
    if simulate_result:
        print("\n7. Test alternative product (higher value, lower risk)")
        alt_params = product_params.copy()
        alt_params["perceived_value_score"] = 0.9
        alt_params["perceived_risk_score"] = 0.1

        simulate_product(
            alt_params,
            population_size=10000,
            mc_iterations=50,
        )

    # Summary
    print("\n" + "=" * 80)
    print("EXAMPLE WORKFLOW COMPLETE")
    print("=" * 80)
    print("\nKey Results:")
    if simulate_result:
        print(
            f"  Adoption Rate: {simulate_result['adjusted_adoption_rate']:.4f} "
            f"(±{simulate_result['confidence_interval'][1] - simulate_result['adjusted_adoption_rate']:.4f})"
        )
        print(f"  Top Driver: {simulate_result['top_positive_drivers'][0]}")
        print(f"  Most Sensitive Cluster: {simulate_result['most_sensitive_cluster']}")


if __name__ == "__main__":
    run_example_workflow()
