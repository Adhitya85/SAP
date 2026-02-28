"""
Configuration and constants for the Persona-Based Adoption Simulation System.
Centralized source for all tunable parameters.
"""

from typing import Dict
import os

# ============================================================================
# SYSTEM CONFIGURATION
# ============================================================================

# Model artifact persistence directory
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Model artifact filenames
PERSONA_MODEL_FILE = "persona_model.pkl"
BASELINE_MODEL_FILE = "baseline_model.pkl"
SCALER_FILE = "scaler.pkl"
ENCODER_FILE = "encoder.pkl"
METADATA_FILE = "metadata.json"

# Schema version for validation
SCHEMA_VERSION = "1.0.0"

# ============================================================================
# PERSONA EXTRACTION PARAMETERS (PHASE A)
# ============================================================================

# Number of clusters for KMeans
DEFAULT_N_CLUSTERS = 4

# KMeans random state for reproducibility
KMEANS_RANDOM_STATE = 42

# Features to use for clustering (demographic + behavioral, NOT target)
CLUSTERING_FEATURES = [
    "age",
    "income",
    "digital_usage_score",
    "risk_tolerance_score",
    "price_sensitivity_score",
    "trust_score",
    "novelty_openness_score",
    "switching_resistance_score",
]

# ============================================================================
# BASELINE MODEL PARAMETERS (PHASE A)
# ============================================================================

# Logistic Regression parameters
BASELINE_MODEL_MAX_ITER = 2000
BASELINE_MODEL_RANDOM_STATE = 42
BASELINE_MODEL_VERBOSE = 0

# ============================================================================
# SYNTHETIC POPULATION PARAMETERS (PHASE B)
# ============================================================================

# Default synthetic population size
DEFAULT_SYNTHETIC_POPULATION_SIZE = 50000

# Random seed for reproducible synthetic generation
SYNTHETIC_GENERATION_RANDOM_SEED = 42

# ============================================================================
# PRODUCT PARAMETER WEIGHTS (Alpha coefficients)
# Transformation: logit_adjusted = logit_base + Σ(αi * parameter_i)
# ============================================================================

# Default alpha weights (STRICT ORDER - DO NOT CHANGE)
DEFAULT_ALPHA_WEIGHTS: Dict[str, float] = {
    "perceived_value_score": 0.8,          # α1: positive impact on adoption
    "price_value": -0.6,                   # α2: negative impact (higher price = lower adoption)
    "perceived_risk_score": -0.7,          # α3: negative impact
    "marketing_intensity_score": 0.5,      # α4: positive impact
    "novelty_level": -0.4,                 # α5: negative impact (novelty barrier)
    "onboarding_complexity_score": -0.6,   # α6: negative impact
    "feature_depth_score": 0.3,            # α7: positive impact
    "device_requirement_score": -0.5,      # α8: negative impact
}

# Alpha weight ordering (for consistent feature mapping)
ALPHA_WEIGHT_ORDER = [
    "perceived_value_score",
    "price_value",
    "perceived_risk_score",
    "marketing_intensity_score",
    "novelty_level",
    "onboarding_complexity_score",
    "feature_depth_score",
    "device_requirement_score",
]

# ============================================================================
# MONTE CARLO SIMULATION PARAMETERS (PHASE B)
# ============================================================================

# Number of simulation iterations
DEFAULT_MONTE_CARLO_ITERATIONS = 100

# Random seed for reproducible Monte Carlo
MONTE_CARLO_RANDOM_SEED = 42

# Bounds for adoption probability (clamping)
ADOPTION_PROBABILITY_MIN = 0.0001
ADOPTION_PROBABILITY_MAX = 0.9999

# ============================================================================
# SENSITIVITY ANALYSIS PARAMETERS
# ============================================================================

# Perturbation delta for sensitivity analysis (percentage point change)
SENSITIVITY_ANALYSIS_DELTA = 0.05  # 5% change

# Number of top drivers to return
TOP_DRIVERS_COUNT = 3

# ============================================================================
# PRICE SENSITIVITY CURVE PARAMETERS
# ============================================================================

# Price points for sensitivity curve (normalized 0-1 scale)
PRICE_CURVE_POINTS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

# ============================================================================
# VALIDATION PARAMETERS
# ============================================================================

# Confidence interval level (95%)
CONFIDENCE_INTERVAL_LEVEL = 0.95

# Minimum required training samples
MIN_TRAINING_SAMPLES = 100

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_FILE = "simulation.log"

# ============================================================================
# API CONFIGURATION
# ============================================================================

API_TITLE = "Persona-Based Adoption Simulation API"
API_VERSION = "1.0.0"
API_DESCRIPTION = "Enterprise-grade adoption simulation platform"

# ============================================================================
# FEATURE DEFINITIONS
# ============================================================================

# Demographic features (to be one-hot encoded)
DEMOGRAPHIC_FEATURES = [
    "age",
    "income",
    "education_level",
    "occupation_category",
    "region_type",
]

# Behavioral features (numeric, 0-1 or unbounded)
BEHAVIORAL_FEATURES = [
    "digital_usage_score",
    "risk_tolerance_score",
    "price_sensitivity_score",
    "trust_score",
    "novelty_openness_score",
    "switching_resistance_score",
]

# Product parameter features
PRODUCT_PARAMETERS = [
    "perceived_value_score",
    "price_value",
    "perceived_risk_score",
    "novelty_level",
    "marketing_intensity_score",
    "onboarding_complexity_score",
    "feature_depth_score",
    "device_requirement_score",
]

# Target variable
TARGET_VARIABLE = "historical_adoption"

# ============================================================================
# DATA VALIDATION BOUNDS
# ============================================================================

# Score validation (0-1 scores)
SCORE_MIN = 0.0
SCORE_MAX = 1.0

# Numeric feature bounds
NUMERIC_MIN = -float("inf")
NUMERIC_MAX = float("inf")

# Categorical valid values
VALID_EDUCATION_LEVELS = ["high_school", "bachelors", "masters", "phd"]
VALID_OCCUPATION_CATEGORIES = ["student", "employed", "entrepreneur", "retired"]
VALID_REGION_TYPES = ["urban", "semi-urban", "rural"]

# Demographic categorical values
VALID_COMPANY_SIZES = ["small", "medium", "large", "enterprise"]
VALID_INDUSTRY_VERTICALS = ["tech", "finance", "healthcare", "manufacturing", "retail", "other"]
VALID_JOB_ROLES = ["executive", "manager", "specialist", "support", "other"]

# Psychographic categorical values
VALID_PERSONALITY_TYPES = ["innovator", "early_adopter", "pragmatist", "conservative", "skeptic"]
VALID_LIFESTYLE_SEGMENTS = ["premium", "mainstream", "value", "budget"]

# Technical categorical values
VALID_PRIMARY_DEVICES = ["mobile", "desktop", "tablet", "mixed"]
