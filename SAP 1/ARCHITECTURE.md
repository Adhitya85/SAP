# System Architecture Document

## Executive Summary

This is an enterprise-grade persona-based adoption simulation platform implementing a two-phase probabilistic approach to modeling product adoption. The system separates model training (Phase A) from simulation (Phase B), ensuring stateless, reproducible simulations without runtime retraining.

## Key Design Principles

1. **Separation of Concerns**: Phase A (training) and Phase B (simulation) are completely decoupled
2. **Artifact Persistence**: All Phase A outputs are persisted and reused for unlimited Phase B runs
3. **Mathematical Coherence**: All transformations are based on explicit, documented formulas
4. **Deterministic Reproducibility**: Fixed random seeds ensure identical outputs for identical inputs
5. **Full Interpretability**: No black-box models; all coefficients and parameters are inspectable
6. **Strict Schema Validation**: All inputs and outputs conform to exactly defined schemas

## Phase A: Offline Training Pipeline

### Purpose
Train persona-based behavioral models on historical product adoption data once, then reuse forever.

### Data Flow

```
Raw Training Data
    ↓
[DATA PREPROCESSING LAYER]
    • One-hot encode categorical demographics
    • Standardize numeric behavioral features
    • Output: X ∈ R^(n × p), encoded feature names
    ↓
[PERSONA EXTRACTION LAYER - UNSUPERVISED]
    • Apply KMeans clustering on demographic + behavioral features
    • Do NOT include target variable
    • Output: cluster labels, centroids, proportions, variances
    ↓
[BASELINE BEHAVIORAL MODEL - SUPERVISED]
    • Augment features with one-hot cluster labels
    • Fit Logistic Regression: P(adopt) = σ(βX + intercept)
    • Output: coefficients, intercept, feature ordering
    ↓
[ARTIFACT PERSISTENCE]
    • persona_model.pkl  (KMeans + metadata)
    • baseline_model.pkl (LogisticRegression + coefficients)
    • scaler.pkl (StandardScaler for behavioral features)
    • encoder.pkl (OneHotEncoder for demographics)
    • metadata.json (feature names, alpha weights, version)
```

### Mathematical Formulation

#### Data Preprocessing
```
For demographic features D = [education, occupation, region]:
    X_D_encoded = OneHotEncoder.fit_transform(D)
    
For behavioral features B = [digital_usage, risk_tolerance, ...]:
    X_B_scaled = StandardScaler.fit_transform(B)
    
X = concatenate([X_D_encoded, X_B_scaled])
```

#### Persona Extraction
```
KMeans clustering:
    min_c Σ_i ||x_i - μ_c_i||²
    
Output:
    • μ = {μ_1, ..., μ_k} (cluster centroids)
    • l_i = cluster assignment for sample i
    • π_c = |{i: l_i = c}| / n (cluster proportions)
    • σ²_c_j = variance of feature j in cluster c
```

#### Baseline Model
```
Features:
    X_baseline = concatenate([X, one_hot(cluster_labels)])
    
Logistic Regression:
    P_base(i) = σ(β^T x_i + β_0)
    
    where σ(z) = 1 / (1 + exp(-z))
    
Fit via Maximum Likelihood:
    max_β Σ_i [y_i log(σ(β^T x_i + β_0)) + (1-y_i) log(1 - σ(β^T x_i + β_0))]
```

### Artifacts Stored

| Artifact | Type | Purpose |
|----------|------|---------|
| `persona_model.pkl` | KMeans + dict | Cluster centroids, proportions, variances for synthetic generation |
| `baseline_model.pkl` | LogisticRegression + dict | Coefficients β, intercept β_0, feature ordering |
| `scaler.pkl` | StandardScaler | Fitted scaler for behavioral features |
| `encoder.pkl` | OneHotEncoder | Fitted encoder for demographic categories |
| `metadata.json` | JSON | Version, timestamp, feature names, alpha weights |

## Phase B: Online Simulation Pipeline

### Purpose
Simulate adoption for new products using pre-trained Phase A models without retraining.

### Data Flow

```
Product A Parameters (value, price, risk, novelty, ...)
    ↓
[ARTIFACT VALIDATION & LOADING]
    • Verify all Phase A artifacts exist
    • Load persona_model, baseline_model, scaler, encoder
    • Validate schema versions and feature ordering
    ↓
[SYNTHETIC POPULATION GENERATION]
    • For each cluster c:
        - n_c = proportional number of agents
        - Sample from N(μ_c, Σ_c) where μ = centroid, Σ = variances
    • Output: X_synthetic (n_agents × p), cluster assignments
    ↓
[BASELINE PREDICTION]
    • Add one-hot cluster features to synthetic population
    • Compute P_base using baseline model
    • Output: baseline probabilities, logits
    ↓
[PRODUCT PARAMETER INJECTION]
    • Transform baseline logits using product parameters
    • logit_adjusted = logit_base + Σ(α_i * param_i)
    • Convert back to probabilities via logistic
    • Output: P_final ∈ (0.0001, 0.9999)
    ↓
[MONTE CARLO SIMULATION]
    • For each iteration m = 1..M:
        - adoption_m ~ Bernoulli(P_final)
        - rate_m = mean(adoption_m)
    • Aggregate statistics
    • Output: adoption rates, variances, confidence intervals
    ↓
[SENSITIVITY ANALYSIS]
    • For each product parameter:
        - Perturb by Δ
        - Recompute adoption rate
        - Measure impact
    • Identify top positive and negative drivers
    • Output: driver rankings, price elasticity curve
    ↓
[STRUCTURED JSON OUTPUT]
    • Conform to strict schema
    • No additional undocumented fields
```

### Mathematical Formulation

#### Synthetic Population Generation
```
For cluster c with centroid μ_c and variance σ²_c:
    n_c = round(N × π_c)
    
    Sample agents:
    X_c ~ N(μ_c, Σ_c)  where Σ_c is diagonal with σ²_c
    
    For bounded features (scores), apply clipping:
    X_c[:,j] = clip(X_c[:,j], 0, 1)  if feature j is a score
```

#### Baseline Prediction on Synthetic Population
```
X_synthetic_clustered = concatenate([X_synthetic, one_hot(cluster_assignments)])

logit_base_i = β^T x_synthetic_i + β_0
P_base_i = σ(logit_base_i)
```

#### Product Parameter Transformation
```
Logit transformation:
    logit_adjusted_i = logit_base_i + Σ_j α_j × param_j
    
    where α = {α1, ..., α8} are configurable weights
    
    Weights (default):
        α1_perceived_value = +0.8
        α2_price = -0.6
        α3_risk = -0.7
        α4_marketing = +0.5
        α5_novelty = -0.4
        α6_complexity = -0.6
        α7_feature_depth = +0.3
        α8_device_requirement = -0.5

Probability transformation:
    P_final_i = σ(logit_adjusted_i)
    
    Clamp: P_final_i = clip(P_final_i, 0.0001, 0.9999)
```

#### Monte Carlo Simulation
```
For m = 1 to M:
    For i = 1 to n:
        adoption_m_i ~ Bernoulli(P_final_i)
    
    adoption_rate_m = (1/n) × Σ_i adoption_m_i

Aggregated statistics:
    Overall rate = mean(adoption_rate_m)
    Variance = var(adoption_rate_m)
    
Confidence Interval (95%):
    CI = [percentile(adoption_rates, 2.5), percentile(adoption_rates, 97.5)]

Per-cluster rates:
    adoption_rate_c = mean(adoption_i) for agents in cluster c
    population_share_c = |cluster_c| / n
```

#### Sensitivity Analysis
```
For each product parameter param_j:
    # Baseline rate
    rate_base = compute_adoption(product_params)
    
    # Perturbed rate
    params_perturbed = product_params.copy()
    params_perturbed[j] = min(1.0, params_perturbed[j] + Δ)
    rate_perturbed = compute_adoption(params_perturbed)
    
    # Impact
    impact_j = rate_perturbed - rate_base

Ranking:
    Top positive drivers = top-3 params with impact > 0
    Top negative drivers = bottom-3 params with impact < 0
    Most sensitive cluster = cluster with largest mean |impact|

Price Elasticity:
    For price ∈ [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        params[price_value] = price
        adoption(price) = mean(sigmoid(logit_adjusted))
```

## System Components

### 1. Data Pipeline (`data_pipeline.py`)

**Class: DataPreprocessor**

Responsibilities:
- Fit OneHotEncoder on categorical demographics
- Fit StandardScaler on behavioral features
- Transform raw data to encoded form
- Persist encoder and scaler

**Key Methods:**
- `fit_and_transform(data)`: Fit and transform training data
- `transform(data)`: Transform new data using fitted encoder/scaler
- `persist()`: Save encoder/scaler to disk
- `load()`: Load fitted encoder/scaler from disk

**Design Decision:**
Fit encoder/scaler only on Phase A data, then reuse for Phase B synthetic data (after reverse scaling if needed).

### 2. Persona Extraction (`persona_extraction.py`)

**Class: PersonaExtractor**

Responsibilities:
- Fit KMeans on demographic + behavioral features (NOT target)
- Store cluster centroids, proportions, feature variances
- Enable synthetic population generation in Phase B

**Key Methods:**
- `fit(X, feature_names)`: Fit KMeans with k clusters
- `persist()`: Save persona model to disk
- `load()`: Load persona model from disk

**Design Decision:**
Never include target variable in clustering. Cluster centroids are treated as population archetypes independent of product.

### 3. Baseline Model (`baseline_model.py`)

**Class: BaselineModel**

Responsibilities:
- Fit Logistic Regression on demographic + behavioral + cluster features
- Store coefficients and intercept
- Provide baseline probability and logit predictions

**Key Methods:**
- `fit(X, y, feature_names)`: Fit logistic regression
- `predict_proba(X)`: Predict adoption probability
- `get_baseline_logit(X)`: Get logit (log-odds) values
- `persist()`: Save model to disk
- `load()`: Load model from disk

**Design Decision:**
Cluster labels are augmented AFTER preprocessing. Feature ordering is strictly maintained.

### 4. Synthetic Population (`synthetic_population.py`)

**Class: SyntheticPopulationGenerator**

Responsibilities:
- Generate agents from cluster centroids using stored variances
- Ensure proportional allocation across clusters
- Add one-hot cluster features

**Key Methods:**
- `generate(...)`: Create synthetic agents from centroids
- `add_cluster_features(...)`: Append one-hot cluster encodings

**Design Decision:**
Sampling is done in encoded feature space. Bounded features are clipped to [0,1].

### 5. Product Simulation (`product_simulation.py`)

**Class: ProductSimulator**

Responsibilities:
- Apply logit transformation using product parameters
- Compute probabilities via sigmoid
- Run Monte Carlo simulation
- Aggregate statistics per cluster

**Key Methods:**
- `compute_logit_transformation(...)`: Apply product parameters
- `logit_to_probability(...)`: Convert logits to probabilities
- `run_monte_carlo_simulation(...)`: Sample adoption decisions
- `compute_statistics(...)`: Aggregate results

**Design Decision:**
All transformations are element-wise (per-agent). No matrix operations on adoption probabilities.

### 6. Sensitivity Analysis (`sensitivity_analysis.py`)

**Class: SensitivityAnalyzer**

Responsibilities:
- One-at-a-time parameter perturbation
- Ranking of drivers
- Price elasticity curve computation

**Key Methods:**
- `analyze(...)`: Perform sensitivity analysis
- `price_elasticity_curve(...)`: Compute adoption vs price

**Design Decision:**
Each parameter is varied independently. Impact is measured as absolute adoption rate change.

### 7. Training Orchestrator (`training.py`)

**Class: TrainingOrchestrator**

Responsibilities:
- Coordinate Phase A pipeline
- Execute steps in correct order
- Persist all artifacts
- Return training metrics

**Key Methods:**
- `execute_training_pipeline(...)`: Run full Phase A

**Design Decision:**
Single entry point for entire Phase A. No partial training.

### 8. Simulation Orchestrator (`simulation.py`)

**Class: SimulationOrchestrator**

Responsibilities:
- Coordinate Phase B pipeline
- Validate artifact integrity
- Load and manage artifacts
- Execute simulation steps
- Format output

**Key Methods:**
- `validate_artifacts()`: Check Phase A artifacts exist
- `load_artifacts()`: Load all Phase A models
- `execute_simulation_pipeline(...)`: Run full Phase B

**Design Decision:**
Template Method pattern orchestrates simulation sequence. No modifications to loaded artifacts during simulation.

### 9. FastAPI Application (`main.py`)

**Endpoints:**

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Health check |
| `/train` | POST | Phase A training |
| `/simulate` | POST | Phase B simulation |
| `/model-metadata` | GET | Model status and metadata |

### 10. Configuration (`config.py`)

Centralized parameter management:
- Clustering parameters
- Model training hyperparameters
- Synthetic population size
- Alpha weights for product parameters
- Monte Carlo parameters
- Data validation bounds

### 11. Schemas (`schemas.py`)

Pydantic models for strict validation:
- `TrainingDataRow`: Individual training observation
- `TrainingRequest`: /train request body
- `ProductParameters`: Product parameter container
- `SimulationRequest`: /simulate request body
- `SimulationResponse`: Strict output schema
- `ModelMetadata`: /model-metadata response

### 12. Utilities (`utils.py`)

Logging, error handling, and validation:
- `get_logger()`: Configured logger
- Custom exceptions: ModelNotTrainedException, SchemaValidationException, etc.
- `validate_model_artifacts_exist()`: Check artifact presence
- `validate_feature_ordering()`: Ensure feature consistency

## Feature Ordering Contract

**CRITICAL INVARIANT:**

Feature ordering must be identical across all phases:

```
Phase A Preprocessing Output:
    [education_encoded, occupation_encoded, region_encoded,
     digital_usage, risk_tolerance, price_sensitivity, trust, novelty, switching]

Phase A Baseline Model Input:
    [feature1, feature2, ..., feature_p, cluster_0, cluster_1, cluster_2, cluster_3]

Phase B Synthetic Population:
    [generated features in same order as Phase A preprocessing]
    + one-hot cluster features
    (same order as Phase A)

Phase B Baseline Prediction:
    [synthetic population features]  -> same order as Phase A
```

**Validation:**
- metadata.json stores baseline_feature_names
- SimulationOrchestrator validates feature counts
- Any mismatch raises FeatureMismatchException

## Artifact Format and Versioning

### metadata.json Structure
```json
{
  "schema_version": "1.0.0",
  "training_timestamp": "2026-02-28T10:30:45.123456",
  "n_samples": 1000,
  "n_clusters": 4,
  "cluster_proportions": {"0": 0.25, "1": 0.26, "2": 0.24, "3": 0.25},
  "baseline_feature_names": ["feat1", "feat2", ..., "cluster_0", "cluster_1", ...],
  "alpha_weights": {
    "perceived_value_score": 0.8,
    "price_value": -0.6,
    ...
  },
  "alpha_weight_order": ["perceived_value_score", "price_value", ...]
}
```

## Error Handling Strategy

### Schema Validation
- All inputs validated by Pydantic before processing
- Invalid schema → HTTP 400
- Clear error messages indicating which field failed

### Model State Validation
- Missing artifacts → HTTP 400 (ModelNotTrainedException)
- Feature mismatch → HTTP 400 (FeatureMismatchException)
- Artifact load failure → HTTP 500 (ArtifactLoadException)

### Data Validation
- Non-numeric features → validation error
- Out-of-bounds values (scores > 1) → validation error
- Invalid categorical values → validation error

### Logging
- All operations logged to console and simulation.log
- DEBUG level for detailed parameter values
- ERROR level with full exception traceback
- INFO level for pipeline progress

## Reproducibility Guarantees

### Fixed Seeds
```
config.KMEANS_RANDOM_STATE = 42
config.SYNTHETIC_GENERATION_RANDOM_SEED = 42
config.MONTE_CARLO_RANDOM_SEED = 42
config.BASELINE_MODEL_RANDOM_STATE = 42
```

### Implications
1. Training on same data always produces identical clusters
2. Simulation with same parameters always produces identical adoption rates
3. Exact decimal match, not approximate

### Reuse Across Servers
- Artifacts are portable (pickled objects + JSON metadata)
- Can train on Server A, persist artifacts, run simulations on Server B
- Require compatible scikit-learn/numpy/pandas versions

## Performance Characteristics

### Computational Complexity

| Operation | Complexity | Typical Time |
|-----------|-----------|--------------|
| Phase A Training (n=1000, p=15) | O(npi) | 2-5 sec |
| KMeans (k=4, iter=10) | O(nki) | 0.5 sec |
| Logistic Regression fit | O(np²) | 0.1 sec |
| Synthetic Generation (a=50k) | O(ap) | 0.5 sec |
| Baseline Prediction (a=50k) | O(ap) | 0.2 sec |
| Monte Carlo (a=50k, m=100) | O(am) | 5 sec |
| Sensitivity (8 params, a=50k) | O(8 × am) | 40 sec |
| **Total Phase B** | - | **45 sec** |

### Memory Usage
- Artifact Storage: ~10 MB
- Synthetic Population (50k agents): ~15 MB
- Monte Carlo Arrays: ~40 MB (50k × 100 iterations)
- Peak Memory: ~60 MB

## Extensions and Customization

### Custom Alpha Weights
```python
# At simulation time
custom_weights = {
    "perceived_value_score": 1.0,
    "price_value": -0.5,
    ...
}

result = SimulationOrchestrator.execute_simulation_pipeline(
    product_params=...,
    alpha_weights=custom_weights
)
```

### Custom Cluster Count
```python
# At training time
TrainingOrchestrator.execute_training_pipeline(
    training_data,
    n_clusters=6  # instead of default 4
)
```

### Custom Hyperparameters
Edit config.py:
```python
DEFAULT_N_CLUSTERS = 6
DEFAULT_SYNTHETIC_POPULATION_SIZE = 100000
DEFAULT_MONTE_CARLO_ITERATIONS = 200
```

## Testing Strategy

### Unit Tests
- Individual component tests for each module
- Mock dependencies where needed

### Integration Tests
- Full Phase A pipeline with synthetic data
- Full Phase B pipeline using trained model
- Reproducibility tests (run twice, compare exact results)
- Sensitivity tests (verify parameter impact direction)

### End-to-End Tests
- API client example demonstrates full workflow
- Exercises all three endpoints

## Security and Production Considerations

### Input Validation
- All user inputs validated by Pydantic
- Schema strict (no extra fields allowed)
- Bounds checking on all numeric parameters

### Model Integrity
- Artifacts versioned via metadata.json
- Feature ordering validated before simulation
- Mismatch leads to explicit error (fail-fast)

### Logging and Monitoring
- All operations logged for audit trail
- Errors logged with full context
- No sensitive data logged (no customer identifiers)

### Scalability
- Stateless API (no server-side session state)
- Artifacts can be cached or distributed
- Horizontal scaling possible (train on Server 1, simulate on Servers 2-N)

## Conclusion

This architecture strictly follows the specified requirements:

✅ Two fully separated pipelines
✅ No retraining during simulation
✅ Artifact persistence and reuse
✅ Mathematical coherence and explicit formulas
✅ Full interpretability (no black-box models)
✅ Deterministic reproducibility
✅ Strict schema validation
✅ Comprehensive error handling
✅ Enterprise-grade logging
✅ Portable artifacts (train anywhere, simulate anywhere)
