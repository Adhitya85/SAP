"""
FastAPI application for Persona-Based Adoption Simulation Backend.

Endpoints:
- POST /train: Execute Phase A training pipeline
- POST /simulate: Execute Phase B simulation pipeline
- GET /model-metadata: Get model metadata and status
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import config
from schemas import (
    TrainingRequest,
    TrainingResponse,
    TrainingMetrics,
    SimulationRequest,
    SimulationResponse,
    ModelMetadata,
    ClusterBreakdown,
    PricePoint,
    ErrorDetail,
)
from training import TrainingOrchestrator
from simulation import SimulationOrchestrator
from utils import (
    get_logger,
    ModelNotTrainedException,
    SchemaValidationException,
    DataPreprocessingException,
)
import os
import json

# ============================================================================
# FASTAPI APPLICATION SETUP
# ============================================================================

app = FastAPI(
    title=config.API_TITLE,
    version=config.API_VERSION,
    description=config.API_DESCRIPTION,
)

# ============================================================================
# CORS CONFIGURATION
# ============================================================================
# Enable CORS for frontend development (localhost:3000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logger = get_logger(__name__)

logger.info("Application initialized with CORS enabled")

# ============================================================================
# HEALTH CHECK
# ============================================================================


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


# ============================================================================
# ENDPOINT: POST /train
# ============================================================================


@app.post("/train")
def train(request: TrainingRequest) -> TrainingResponse:
    """
    Phase A: Train persona model on historical data.

    Inputs:
    - training data rows with demographics, behaviors, historical adoption
    - optional: number of clusters (default 4)

    Process:
    1. Data preprocessing (encode categorical, scale numeric)
    2. Persona extraction via KMeans
    3. Baseline model training via Logistic Regression
    4. Artifact persistence

    Returns:
    - Training metrics (samples, features, clusters, model score)

    Raises:
    - 400: Schema validation error
    - 500: Training pipeline error
    """
    logger.info(f"POST /train received. Samples: {len(request.data)}, Clusters: {request.n_clusters}")

    try:
        # Convert request to DataFrame
        data_dicts = [row.dict() for row in request.data]
        training_df = pd.DataFrame(data_dicts)

        logger.info(f"Training data shape: {training_df.shape}")

        # Execute training pipeline
        metrics = TrainingOrchestrator.execute_training_pipeline(
            training_df, n_clusters=request.n_clusters
        )

        # Format response
        training_metrics = TrainingMetrics(
            n_samples=metrics["n_samples"],
            n_features=metrics["n_features"],
            n_clusters=metrics["n_clusters"],
            cluster_distribution=metrics["cluster_distribution"],
            baseline_model_score=metrics["baseline_model_score"],
            schema_version=metrics["schema_version"],
            training_timestamp=metrics["training_timestamp"],
        )

        response = TrainingResponse(
            success=True,
            message="Training pipeline executed successfully",
            metrics=training_metrics,
        )

        logger.info("POST /train response: success")
        return response

    except DataPreprocessingException as e:
        logger.error(f"POST /train error (data): {e}")
        raise HTTPException(status_code=400, detail=f"Training failed: {str(e)}")
    except Exception as e:
        logger.error(f"POST /train error (unexpected): {e}")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


# ============================================================================
# ENDPOINT: POST /simulate
# ============================================================================


@app.post("/simulate")
def simulate(request: SimulationRequest) -> SimulationResponse:
    """
    Phase B: Simulate adoption for new product using trained models.

    Inputs:
    - Product A parameters (value, price, risk, novelty, marketing, etc.)
    - optional: synthetic population size (default 50,000)
    - optional: Monte Carlo iterations (default 100)
    - optional: custom alpha weights

    Process:
    1. Load Phase A artifacts (persona model, baseline model)
    2. Generate synthetic population from cluster centroids
    3. Compute baseline adoption probabilities
    4. Apply product parameters via logit transformation
    5. Run Monte Carlo simulation
    6. Compute statistics and confidence intervals
    7. Sensitivity analysis
    8. Price elasticity curve

    Returns:
    - Adoption rates (baseline vs adjusted)
    - Confidence intervals
    - Per-cluster breakdown
    - Top drivers (positive and negative)
    - Most sensitive cluster
    - Price sensitivity curve

    Raises:
    - 400: Model not trained, schema validation error
    - 500: Simulation pipeline error
    """
    logger.info(
        f"POST /simulate received. Population: {request.synthetic_population_size}, "
        f"Iterations: {request.monte_carlo_iterations}"
    )

    try:
        # Extract parameters
        product_params = request.product_parameters.dict()
        alpha_weights = request.alpha_weights

        # Extract population attributes
        population_attributes = {
            "population_avg_digital_usage": request.population_avg_digital_usage,
            "population_avg_risk_tolerance": request.population_avg_risk_tolerance,
            "population_avg_tech_proficiency": request.population_avg_tech_proficiency,
            "population_avg_adoption_speed": request.population_avg_adoption_speed,
            "population_avg_loyalty": request.population_avg_loyalty,
        }

        logger.debug(f"Product parameters: {product_params}")
        logger.debug(f"Population attributes: {population_attributes}")

        # Execute simulation pipeline
        simulation_result = SimulationOrchestrator.execute_simulation_pipeline(
            product_params=product_params,
            synthetic_population_size=request.synthetic_population_size,
            monte_carlo_iterations=request.monte_carlo_iterations,
            alpha_weights=alpha_weights,
            population_attributes=population_attributes,
        )

        # Convert cluster breakdown to response format
        cluster_breakdown = [
            ClusterBreakdown(
                cluster_id=item["cluster_id"],
                adoption_rate=item["adoption_rate"],
                population_share=item["population_share"],
            )
            for item in simulation_result["cluster_breakdown"]
        ]

        # Convert price curve to response format
        price_curve = [
            PricePoint(price=item["price"], adoption=item["adoption"])
            for item in simulation_result["price_sensitivity_curve"]
        ]

        # Build response
        response = SimulationResponse(
            baseline_adoption_rate=simulation_result["baseline_adoption_rate"],
            adjusted_adoption_rate=simulation_result["adjusted_adoption_rate"],
            adoption_variance=simulation_result["adoption_variance"],
            confidence_interval=simulation_result["confidence_interval"],
            cluster_breakdown=cluster_breakdown,
            top_positive_drivers=simulation_result["top_positive_drivers"],
            top_negative_drivers=simulation_result["top_negative_drivers"],
            most_sensitive_cluster=simulation_result["most_sensitive_cluster"],
            price_sensitivity_curve=price_curve,
        )

        logger.info("POST /simulate response: success")
        return response

    except ModelNotTrainedException as e:
        logger.error(f"POST /simulate error (not trained): {e}")
        raise HTTPException(
            status_code=400, detail=f"Model not trained: {str(e)}"
        )
    except Exception as e:
        logger.error(f"POST /simulate error (unexpected): {e}")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


# ============================================================================
# ENDPOINT: GET /model-metadata
# ============================================================================


@app.get("/model-metadata")
def get_model_metadata() -> ModelMetadata:
    """
    Get model metadata and status.

    Returns:
    - Feature list
    - Number of clusters
    - Training timestamp
    - Alpha weights
    - Schema version
    - Model status (trained or not_trained)

    Raises:
    - 500: Error reading metadata
    """
    logger.info("GET /model-metadata received")

    try:
        # Check if model exists
        metadata_path = os.path.join(config.MODELS_DIR, config.METADATA_FILE)

        if not os.path.exists(metadata_path):
            response = ModelMetadata(
                feature_list=[],
                cluster_count=0,
                training_timestamp="",
                alpha_weights={},
                schema_version=config.SCHEMA_VERSION,
                model_status="not_trained",
            )
            logger.info("GET /model-metadata response: not_trained")
            return response

        # Load metadata
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        response = ModelMetadata(
            feature_list=metadata["baseline_feature_names"],
            cluster_count=metadata["n_clusters"],
            training_timestamp=metadata["training_timestamp"],
            alpha_weights=metadata["alpha_weights"],
            schema_version=metadata["schema_version"],
            model_status="trained",
            learned_coefficients=metadata.get("learned_coefficients"),
            learned_intercept=metadata.get("learned_intercept"),
        )

        logger.info("GET /model-metadata response: trained")
        return response

    except Exception as e:
        logger.error(f"GET /model-metadata error: {e}")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


# ============================================================================
# ERROR HANDLERS
# ============================================================================


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom HTTP exception handler."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "HTTP Error",
            "detail": exc.detail,
            "code": exc.status_code,
        },
    )


# ============================================================================
# STARTUP
# ============================================================================


@app.on_event("startup")
async def startup_event():
    """Application startup."""
    logger.info("Application started")
    logger.info(f"Models directory: {config.MODELS_DIR}")
    logger.info(f"Schema version: {config.SCHEMA_VERSION}")


if __name__ == "__main__":
    import uvicorn

    logger.info("Starting FastAPI server")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )
