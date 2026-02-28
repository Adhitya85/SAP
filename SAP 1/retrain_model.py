"""Quick training script to verify learned coefficients are saved to metadata."""
import pandas as pd
import numpy as np
from training import TrainingOrchestrator

# Generate sample training data
n_samples = 500
data = []

for i in range(n_samples):
    adopted = np.random.binomial(1, 0.5)
    score_mult = 1.2 if adopted else 0.8
    
    row = {
        'age': int(np.random.normal(40, 15)),
        'income': int(np.random.normal(75000, 35000)),
        'education_level': np.random.choice(['high_school', 'bachelors', 'masters', 'phd']),
        'company_size': np.random.choice(['small', 'medium', 'large', 'enterprise']),
        'years_in_role': int(np.random.exponential(3)),
        'industry_vertical': np.random.choice(['technology', 'finance', 'healthcare', 'manufacturing']),
        'job_role': np.random.choice(['executive', 'manager', 'specialist', 'analyst']),
        'digital_usage': min(1.0, max(0.0, np.random.normal(0.6, 0.25) * score_mult)),
        'adoption_speed': min(1.0, max(0.0, np.random.normal(0.55, 0.25) * score_mult)),
        'loyalty': min(1.0, max(0.0, np.random.normal(0.65, 0.2) * score_mult)),
        'risk_tolerance': min(1.0, max(0.0, np.random.normal(0.55, 0.25))),
        'tech_proficiency': min(1.0, max(0.0, np.random.normal(0.6, 0.25) * score_mult)),
        'current_user': np.random.binomial(1, 0.6),
        'product_satisfaction': min(1.0, max(0.0, np.random.normal(0.65, 0.25))),
        'purchase_frequency': min(1.0, max(0.0, np.random.normal(0.5, 0.3) * score_mult)),
        'average_rating': min(5.0, max(1.0, np.random.normal(3.5, 1.0))),
        'usage_intensity': min(1.0, max(0.0, np.random.normal(0.55, 0.25) * score_mult)),
        'product_switch_history': int(np.random.exponential(1.5)),
        'payment_method': np.random.choice(['credit_card', 'bank_transfer', 'subscription']),
        'subscription_tier': np.random.choice(['basic', 'pro', 'enterprise']),
        'feature_usage_count': int(np.random.exponential(4)),
        'last_interaction_days': int(np.random.exponential(30)),
        'support_ticket_count': int(np.random.exponential(2)),
        'personality_type': np.random.choice(['analytical', 'creative', 'business', 'technical']),
        'lifestyle_segment': np.random.choice(['early_adopter', 'mainstream', 'conservative']),
        'primary_device': np.random.choice(['smartphone', 'laptop', 'tablet', 'desktop']),
        'avg_session_duration': int(np.random.exponential(20)),
        'preferred_communication': np.random.choice(['email', 'phone', 'chat', 'in_app']),
        'days_since_signup': int(np.random.exponential(200)),
        'competitor_usage': np.random.binomial(1, 0.3),
        'trust_score': min(1.0, max(0.0, np.random.normal(0.6, 0.25))),
        'novelty_openness_score': min(1.0, max(0.0, np.random.normal(0.55, 0.25) * score_mult)),
        'switching_resistance_score': min(1.0, max(0.0, np.random.normal(0.5, 0.3))),
        'historical_adoption': adopted
    }
    data.append(row)

df = pd.DataFrame(data)
print(f'Training with {len(df)} samples...')
result = TrainingOrchestrator.execute_training_pipeline(df, n_clusters=5)
print(f'\nTraining complete!')
print(f'  n_samples: {result["n_samples"]}')
print(f'  n_features: {result["n_features"]}')
print(f'  n_clusters: {result["n_clusters"]}')
print(f'  baseline_model_score: {result["baseline_model_score"]:.4f}')

# Now verify that learned coefficients were saved
import json
import os
import config
metadata_path = os.path.join(config.MODELS_DIR, config.METADATA_FILE)
with open(metadata_path, "r") as f:
    metadata = json.load(f)

print(f'\nMetadata verification:')
print(f'  learned_coefficients saved: {"learned_coefficients" in metadata}')
print(f'  learned_intercept saved: {"learned_intercept" in metadata}')
if "learned_coefficients" in metadata:
    print(f'  Number of learned coefficients: {len(metadata["learned_coefficients"])}')
    print(f'  Learned intercept: {metadata["learned_intercept"]:.6f}')
