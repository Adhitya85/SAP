# Persona-Based Adoption Simulation Backend

An enterprise-grade platform for simulating product adoption using a two-phase probabilistic approach with persona-based modeling.

## System Overview

The system consists of two fully separated pipelines:

### **PHASE A — Offline Training Pipeline** (Historical Products)
- Trains once on historical product adoption data
- Extracts persona/cluster archetypes via KMeans
- Builds baseline behavioral model via Logistic Regression
- Persists all artifacts for reuse

### **PHASE B — Online Simulation Pipeline** (New Product A)
- Loads trained artifacts
- Generates synthetic population from cluster centroids
- Applies new product parameters via logit transformation
- Runs Monte Carlo simulation to compute adoption probabilities
- Performs sensitivity analysis

**Key Guarantee:** No retraining occurs during simulation. Models trained on Product B can be reused for unlimited Product A simulations.

## Architecture

```
main.py                  # FastAPI application
│
├── config.py           # Central configuration and parameters
├── schemas.py          # Pydantic request/response schemas
├── utils.py            # Logging, error handling, validation
│
├── PHASE A: OFFLINE TRAINING
│   ├── data_pipeline.py        # Data preprocessing (encoding, scaling)
│   ├── persona_extraction.py   # KMeans clustering
│   ├── baseline_model.py       # Logistic Regression
│   └── training.py             # Pipeline orchestration
│
└── PHASE B: ONLINE SIMULATION
    ├── synthetic_population.py # Population generation from centroids
    ├── product_simulation.py   # Logit transformation + Monte Carlo
    ├── sensitivity_analysis.py # Driver impact analysis
    └── simulation.py           # Pipeline orchestration
```

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Create models directory
mkdir -p models
```

## Running the Server

```bash
# Start FastAPI server
python main.py

# The API will be available at http://localhost:8000
# Swagger UI: http://localhost:8000/docs
# ReDoc: http://localhost:8000/redoc
```

## API Endpoints

### **1. POST /train** — Phase A Training Pipeline

Execute training on historical product data.

**Request:**
```json
{
  "data": [
    {
      "age": 35,
      "income": 75000,
      "education_level": "bachelors",
      "occupation_category": "employed",
      "region_type": "urban",
      "digital_usage_score": 0.8,
      "risk_tolerance_score": 0.6,
      "price_sensitivity_score": 0.5,
      "trust_score": 0.7,
      "novelty_openness_score": 0.8,
      "switching_resistance_score": 0.4,
      "historical_adoption": 1
    }
  ],
  "n_clusters": 4
}
```

**Response:**
```json
{
  "success": true,
  "message": "Training pipeline executed successfully",
  "metrics": {
    "n_samples": 1000,
    "n_features": 18,
    "n_clusters": 4,
    "cluster_distribution": {
      "0": 250,
      "1": 260,
      "2": 245,
      "3": 245
    },
    "baseline_model_score": 0.78,
    "schema_version": "1.0.0",
    "training_timestamp": "2026-02-28T10:30:45.123456"
  }
}
```

### **2. POST /simulate** — Phase B Simulation Pipeline

Simulate adoption for a new product.

**Request:**
```json
{
  "product_parameters": {
    "perceived_value_score": 0.75,
    "price_value": 0.4,
    "perceived_risk_score": 0.3,
    "novelty_level": 0.6,
    "marketing_intensity_score": 0.8,
    "onboarding_complexity_score": 0.2,
    "feature_depth_score": 0.7,
    "device_requirement_score": 0.3
  },
  "synthetic_population_size": 50000,
  "monte_carlo_iterations": 100,
  "alpha_weights": null
}
```

**Response:**
```json
{
  "baseline_adoption_rate": 0.45,
  "adjusted_adoption_rate": 0.62,
  "adoption_variance": 0.0015,
  "confidence_interval": [0.58, 0.66],
  "cluster_breakdown": [
    {
      "cluster_id": 0,
      "adoption_rate": 0.55,
      "population_share": 0.25
    }
  ],
  "top_positive_drivers": [
    "perceived_value_score",
    "marketing_intensity_score",
    "feature_depth_score"
  ],
  "top_negative_drivers": [
    "perceived_risk_score",
    "onboarding_complexity_score",
    "device_requirement_score"
  ],
  "most_sensitive_cluster": 2,
  "price_sensitivity_curve": [
    {
      "price": 0.0,
      "adoption": 0.68
    },
    {
      "price": 0.2,
      "adoption": 0.64
    }
  ]
}
```

### **3. GET /model-metadata** — Get Model Status

Retrieve metadata about the trained model.

**Response (Trained):**
```json
{
  "feature_list": [
    "age",
    "income",
    "education_level_bachelors",
    "cluster_0",
    "cluster_1"
  ],
  "cluster_count": 4,
  "training_timestamp": "2026-02-28T10:30:45.123456",
  "alpha_weights": {
    "perceived_value_score": 0.8,
    "price_value": -0.6,
    "perceived_risk_score": -0.7,
    "marketing_intensity_score": 0.5,
    "novelty_level": -0.4,
    "onboarding_complexity_score": -0.6,
    "feature_depth_score": 0.3,
    "device_requirement_score": -0.5
  },
  "schema_version": "1.0.0",
  "model_status": "trained"
}
```

## Configuration

All parameters are centralized in `config.py`:

### Clustering
```python
DEFAULT_N_CLUSTERS = 4
KMEANS_RANDOM_STATE = 42
```

### Synthetic Population
```python
DEFAULT_SYNTHETIC_POPULATION_SIZE = 50000
SYNTHETIC_GENERATION_RANDOM_SEED = 42
```

### Product Parameter Weights (Alpha Coefficients)
```python
DEFAULT_ALPHA_WEIGHTS = {
    "perceived_value_score": 0.8,       # positive impact
    "price_value": -0.6,                # negative impact
    "perceived_risk_score": -0.7,       # negative impact
    "marketing_intensity_score": 0.5,   # positive impact
    "novelty_level": -0.4,              # negative impact
    "onboarding_complexity_score": -0.6,# negative impact
    "feature_depth_score": 0.3,         # positive impact
    "device_requirement_score": -0.5,   # negative impact
}
```

### Monte Carlo
```python
DEFAULT_MONTE_CARLO_ITERATIONS = 100
MONTE_CARLO_RANDOM_SEED = 42
ADOPTION_PROBABILITY_MIN = 0.0001
ADOPTION_PROBABILITY_MAX = 0.9999
```

## Mathematical Formulation

### Baseline Adoption Probability (Phase A)
```
P_base = σ(β_X + intercept)

where σ(x) = 1 / (1 + exp(-x)) is the logistic function
β are learned coefficients
X includes demographics, behaviors, and cluster labels
```

### Product-Adjusted Adoption Probability (Phase B)
```
logit_base = log(P_base / (1 - P_base))

logit_adjusted = logit_base + Σ(αi * parameter_i)

P_final = σ(logit_adjusted)

where:
- αi are configurable weights
- parameter_i are product attributes
```

### Monte Carlo Simulation
```
For each iteration:
  adoption_i ~ Bernoulli(P_final)

Confidence Interval: empirical percentile [2.5%, 97.5%]
```

## Data Schema

### Training Data (Phase A Input)

Each row represents an individual consumer observation:

**Demographic Features:**
- `age` [numeric, ge=0]
- `income` [numeric, ge=0]
- `education_level` [categorical: high_school, bachelors, masters, phd]
- `occupation_category` [categorical: student, employed, entrepreneur, retired]
- `region_type` [categorical: urban, semi-urban, rural]

**Behavioral Features (0-1 scores):**
- `digital_usage_score` [0-1]
- `risk_tolerance_score` [0-1]
- `price_sensitivity_score` [0-1]
- `trust_score` [0-1]
- `novelty_openness_score` [0-1]
- `switching_resistance_score` [0-1]

**Target Variable:**
- `historical_adoption` [binary: 0 or 1]

### Product Parameters (Phase B Input)

**Product A Parameters (0-1 or unbounded):**
- `perceived_value_score` [0-1]
- `price_value` [numeric, unbounded]
- `perceived_risk_score` [0-1]
- `novelty_level` [0-1]
- `marketing_intensity_score` [0-1]
- `onboarding_complexity_score` [0-1]
- `feature_depth_score` [0-1]
- `device_requirement_score` [0-1]

## Model Artifacts

All Phase A artifacts are persisted in the `models/` directory:

- **`persona_model.pkl`** — KMeans cluster model, centroids, and proportions
- **`baseline_model.pkl`** — Logistic Regression coefficients and intercept
- **`scaler.pkl`** — StandardScaler for behavioral features
- **`encoder.pkl`** — OneHotEncoder for categorical features
- **`metadata.json`** — Training metadata (timestamp, feature names, alpha weights)

## Logging

All operations are logged to both console and `simulation.log`:

```
2026-02-28 10:30:45,123 - training - INFO - Fitting KMeans with k=4 on 1000 samples
2026-02-28 10:30:46,456 - training - INFO - KMeans fit complete. Inertia: 1234.5678
2026-02-28 10:30:47,789 - training - INFO - Baseline model training score: 0.7890
```

## Error Handling

The system validates strict schema compliance at every step:

### Training Errors
- Insufficient training samples
- Invalid categorical values
- Missing demographic/behavioral features
- Preprocessing failures

### Simulation Errors
- Model not trained (missing artifacts)
- Feature mismatch (schema version mismatch)
- Invalid product parameters
- Artifact load failures

All errors are logged with full context and returned via HTTP with appropriate status codes:
- `400` — Schema validation, missing model
- `500` — Internal pipeline errors

## Performance Characteristics

### Computational Complexity
- **Training (Phase A):** O(n * p * k * i) where n=samples, p=features, k=clusters, i=KMeans iterations
- **Simulation (Phase B):** O(a * m) where a=synthetic agents, m=MC iterations

### Default Performance
- Training on 1,000 samples: ~2-5 seconds
- Simulation with 50,000 agents, 100 MC iterations: ~5-10 seconds

### Scaling
- Training scales linearly with dataset size
- Simulation is independent of training data size
- Both phases are reproducible and deterministic

## Reproducibility

The system ensures deterministic reproducibility:

1. **Data Pipeline:** Feature ordering is fixed and persisted
2. **Clustering:** Random seed = 42 (configurable)
3. **Baseline Model:** Random seed = 42 (configurable)
4. **Synthetic Generation:** Random seed = 42 (configurable)
5. **Monte Carlo:** Random seed = 42 (configurable)

Any change in configuration will produce different results systematically and predictably.

## Extending the System

### Custom Alpha Weights
Pass custom weights in POST /simulate request:
```json
{
  "alpha_weights": {
    "perceived_value_score": 0.9,
    "price_value": -0.7,
    ...
  }
}
```

### Custom Cluster Count
Pass n_clusters in POST /train request (retrains the model).

### Custom Population Size
Pass synthetic_population_size in POST /simulate request.

### Custom MC Iterations
Pass monte_carlo_iterations in POST /simulate request.

## Validation & Testing

Run tests to validate implementation:
```bash
pytest tests/
```

## License

Enterprise-grade implementation. All rights reserved.

## Support

For issues or questions, refer to the system logs and error messages for diagnostic information.
