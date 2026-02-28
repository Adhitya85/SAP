"""
Pydantic schemas for request/response validation.
Enforces strict type checking and data validation.
"""

from pydantic import BaseModel, Field, validator, root_validator
from typing import List, Dict, Optional
import config

# ============================================================================
# TRAINING REQUEST/RESPONSE SCHEMAS
# ============================================================================


class TrainingDataRow(BaseModel):
    """Single training data observation."""

    # Demographic features
    age: float = Field(..., ge=0)
    income: float = Field(..., ge=0)
    education_level: str = Field(...)
    occupation_category: str = Field(...)
    region_type: str = Field(...)

    # Behavioral features
    digital_usage_score: float = Field(..., ge=0, le=1)
    risk_tolerance_score: float = Field(..., ge=0, le=1)
    price_sensitivity_score: float = Field(..., ge=0, le=1)
    trust_score: float = Field(..., ge=0, le=1)
    novelty_openness_score: float = Field(..., ge=0, le=1)
    switching_resistance_score: float = Field(..., ge=0, le=1)

    # Target
    historical_adoption: int = Field(..., ge=0, le=1)

    @validator("education_level")
    def validate_education_level(cls, v):
        if v not in config.VALID_EDUCATION_LEVELS:
            raise ValueError(
                f"education_level must be one of {config.VALID_EDUCATION_LEVELS}"
            )
        return v

    @validator("occupation_category")
    def validate_occupation_category(cls, v):
        if v not in config.VALID_OCCUPATION_CATEGORIES:
            raise ValueError(
                f"occupation_category must be one of {config.VALID_OCCUPATION_CATEGORIES}"
            )
        return v

    @validator("region_type")
    def validate_region_type(cls, v):
        if v not in config.VALID_REGION_TYPES:
            raise ValueError(
                f"region_type must be one of {config.VALID_REGION_TYPES}"
            )
        return v


class TrainingRequest(BaseModel):
    """POST /train request."""

    data: List[TrainingDataRow] = Field(...)
    n_clusters: Optional[int] = Field(default=config.DEFAULT_N_CLUSTERS, ge=2, le=20)

    @validator("data")
    def validate_data_size(cls, v):
        if len(v) < config.MIN_TRAINING_SAMPLES:
            raise ValueError(
                f"Training data must have at least {config.MIN_TRAINING_SAMPLES} samples"
            )
        return v


class TrainingMetrics(BaseModel):
    """Training completion metrics."""

    n_samples: int
    n_features: int
    n_clusters: int
    cluster_distribution: Dict[int, int]
    baseline_model_score: float
    schema_version: str
    training_timestamp: str


class TrainingResponse(BaseModel):
    """POST /train response."""

    success: bool
    message: str
    metrics: TrainingMetrics


# ============================================================================
# SIMULATION REQUEST/RESPONSE SCHEMAS
# ============================================================================


class ProductParameters(BaseModel):
    """Structured Product A parameters."""

    perceived_value_score: float = Field(..., ge=0, le=1)
    price_value: float = Field(..., ge=0)  # unbounded
    perceived_risk_score: float = Field(..., ge=0, le=1)
    novelty_level: float = Field(..., ge=0, le=1)
    marketing_intensity_score: float = Field(..., ge=0, le=1)
    onboarding_complexity_score: float = Field(..., ge=0, le=1)
    feature_depth_score: float = Field(..., ge=0, le=1)
    device_requirement_score: float = Field(..., ge=0, le=1)


class SimulationRequest(BaseModel):
    """POST /simulate request."""

    product_parameters: ProductParameters = Field(...)
    synthetic_population_size: Optional[int] = Field(
        default=config.DEFAULT_SYNTHETIC_POPULATION_SIZE, ge=1000, le=500000
    )
    monte_carlo_iterations: Optional[int] = Field(
        default=config.DEFAULT_MONTE_CARLO_ITERATIONS, ge=10, le=10000
    )
    alpha_weights: Optional[Dict[str, float]] = Field(
        default=None
    )  # if None, use defaults

    @root_validator
    def validate_alpha_weights_if_provided(cls, values):
        if values.get("alpha_weights") is not None:
            alpha_weights = values["alpha_weights"]
            # All keys must match expected alpha weight keys
            expected_keys = set(config.ALPHA_WEIGHT_ORDER)
            provided_keys = set(alpha_weights.keys())
            if expected_keys != provided_keys:
                raise ValueError(
                    f"alpha_weights must contain exactly these keys: {expected_keys}"
                )
        return values


class ClusterBreakdown(BaseModel):
    """Adoption metrics per cluster."""

    cluster_id: int
    adoption_rate: float
    population_share: float


class PricePoint(BaseModel):
    """Price sensitivity curve point."""

    price: float
    adoption: float


class SimulationResponse(BaseModel):
    """POST /simulate response (STRICT OUTPUT SCHEMA)."""

    baseline_adoption_rate: float
    adjusted_adoption_rate: float
    adoption_variance: float
    confidence_interval: List[float]  # [lower, upper]
    cluster_breakdown: List[ClusterBreakdown]
    top_positive_drivers: List[str]
    top_negative_drivers: List[str]
    most_sensitive_cluster: int
    price_sensitivity_curve: List[PricePoint]


# ============================================================================
# MODEL METADATA SCHEMAS
# ============================================================================


class ModelMetadata(BaseModel):
    """GET /model-metadata response."""

    feature_list: List[str]
    cluster_count: int
    training_timestamp: str
    alpha_weights: Dict[str, float]
    schema_version: str
    model_status: str  # "trained" or "not_trained"


# ============================================================================
# ERROR RESPONSE SCHEMAS
# ============================================================================


class ErrorDetail(BaseModel):
    """Error response format."""

    error: str
    detail: str
    code: int
