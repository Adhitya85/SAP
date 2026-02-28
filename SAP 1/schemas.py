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

    # Behavioral features - Adoption propensity
    digital_usage_score: float = Field(..., ge=0, le=1)
    risk_tolerance_score: float = Field(..., ge=0, le=1)
    price_sensitivity_score: float = Field(..., ge=0, le=1)
    trust_score: float = Field(..., ge=0, le=1)
    novelty_openness_score: float = Field(..., ge=0, le=1)
    switching_resistance_score: float = Field(..., ge=0, le=1)

    # Behavioral features - Loyalty & Adoption speed
    customer_loyalty_score: float = Field(..., ge=0, le=1)
    product_adoption_speed_score: float = Field(..., ge=0, le=1)
    peer_influence_score: float = Field(..., ge=0, le=1)
    brand_affinity_score: float = Field(..., ge=0, le=1)
    recommendation_tendency_score: float = Field(..., ge=0, le=1)
    feature_exploration_tendency: float = Field(..., ge=0, le=1)

    # Product Interaction Features
    previous_purchase_count: int = Field(..., ge=0, le=100)
    average_product_rating: float = Field(..., ge=0, le=5)
    feature_adoption_frequency: float = Field(..., ge=0, le=1)
    customer_lifetime_value_percentile: float = Field(..., ge=0, le=1)
    support_ticket_frequency: float = Field(..., ge=0, le=1)
    product_usage_frequency: float = Field(..., ge=0, le=1)
    competitive_product_exposure: float = Field(..., ge=0, le=1)
    industry_trend_awareness: float = Field(..., ge=0, le=1)

    # Demographic Features (Extended)
    company_size: str = Field(...)
    industry_vertical: str = Field(...)
    job_role: str = Field(...)

    # Psychographic Features
    personality_type: str = Field(...)
    lifestyle_segment: str = Field(...)
    value_alignment_score: float = Field(..., ge=0, le=1)

    # Time-based Features
    customer_tenure_months: int = Field(..., ge=0, le=360)
    seasonal_activity_score: float = Field(..., ge=0, le=1)

    # Technical Features
    primary_device_type: str = Field(...)
    technical_proficiency_score: float = Field(..., ge=0, le=1)
    tech_stack_familiarity: float = Field(..., ge=0, le=1)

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

    @validator("company_size")
    def validate_company_size(cls, v):
        if v not in config.VALID_COMPANY_SIZES:
            raise ValueError(
                f"company_size must be one of {config.VALID_COMPANY_SIZES}"
            )
        return v

    @validator("industry_vertical")
    def validate_industry_vertical(cls, v):
        if v not in config.VALID_INDUSTRY_VERTICALS:
            raise ValueError(
                f"industry_vertical must be one of {config.VALID_INDUSTRY_VERTICALS}"
            )
        return v

    @validator("job_role")
    def validate_job_role(cls, v):
        if v not in config.VALID_JOB_ROLES:
            raise ValueError(
                f"job_role must be one of {config.VALID_JOB_ROLES}"
            )
        return v

    @validator("personality_type")
    def validate_personality_type(cls, v):
        if v not in config.VALID_PERSONALITY_TYPES:
            raise ValueError(
                f"personality_type must be one of {config.VALID_PERSONALITY_TYPES}"
            )
        return v

    @validator("lifestyle_segment")
    def validate_lifestyle_segment(cls, v):
        if v not in config.VALID_LIFESTYLE_SEGMENTS:
            raise ValueError(
                f"lifestyle_segment must be one of {config.VALID_LIFESTYLE_SEGMENTS}"
            )
        return v

    @validator("primary_device_type")
    def validate_primary_device_type(cls, v):
        if v not in config.VALID_PRIMARY_DEVICES:
            raise ValueError(
                f"primary_device_type must be one of {config.VALID_PRIMARY_DEVICES}"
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
    
    # Synthetic population demographic attributes
    population_age_range: Optional[tuple] = Field(default=(25, 65))  # (min, max)
    population_income_range: Optional[tuple] = Field(default=(30000, 200000))
    population_education_distribution: Optional[Dict[str, float]] = Field(default=None)
    population_region_distribution: Optional[Dict[str, float]] = Field(default=None)
    population_company_size_distribution: Optional[Dict[str, float]] = Field(default=None)
    population_industry_distribution: Optional[Dict[str, float]] = Field(default=None)
    
    # Synthetic population behavioral attributes
    population_avg_digital_usage: Optional[float] = Field(default=0.6, ge=0, le=1)
    population_avg_risk_tolerance: Optional[float] = Field(default=0.5, ge=0, le=1)
    population_avg_tech_proficiency: Optional[float] = Field(default=0.6, ge=0, le=1)
    population_avg_adoption_speed: Optional[float] = Field(default=0.55, ge=0, le=1)
    population_avg_loyalty: Optional[float] = Field(default=0.6, ge=0, le=1)
    
    synthetic_population_size: Optional[int] = Field(
        default=config.DEFAULT_SYNTHETIC_POPULATION_SIZE, ge=1000, le=500000
    )
    monte_carlo_iterations: Optional[int] = Field(
        default=config.DEFAULT_MONTE_CARLO_ITERATIONS, ge=10, le=10000
    )
    alpha_weights: Optional[Dict[str, float]] = Field(
        default=None
    )  # if None, use defaults

    @root_validator(skip_on_failure=True)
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
    learned_coefficients: Optional[List[float]] = None  # Learned LR coefficients
    learned_intercept: Optional[float] = None  # Learned LR intercept


# ============================================================================
# ERROR RESPONSE SCHEMAS
# ============================================================================


class ErrorDetail(BaseModel):
    """Error response format."""

    error: str
    detail: str
    code: int
