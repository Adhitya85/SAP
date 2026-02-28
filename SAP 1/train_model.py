#!/usr/bin/env python3
"""Train the model by calling the backend API"""
import requests
import json
import random

# Set random seed for reproducibility
random.seed(42)

# Backend API
API_BASE = 'http://localhost:8000'

# Education levels and occupation categories (must match config.py definitions)
EDUCATION_LEVELS = ['high_school', 'bachelors', 'masters', 'phd']
OCCUPATION_CATEGORIES = ['student', 'employed', 'entrepreneur', 'retired']
REGION_TYPES = ['urban', 'semi-urban', 'rural']

# Demographic categorical values
COMPANY_SIZES = ['small', 'medium', 'large', 'enterprise']
INDUSTRY_VERTICALS = ['tech', 'finance', 'healthcare', 'manufacturing', 'retail', 'other']
JOB_ROLES = ['executive', 'manager', 'specialist', 'support', 'other']

# Psychographic categorical values
PERSONALITY_TYPES = ['innovator', 'early_adopter', 'pragmatist', 'conservative', 'skeptic']
LIFESTYLE_SEGMENTS = ['premium', 'mainstream', 'value', 'budget']

# Technical categorical values
PRIMARY_DEVICES = ['mobile', 'desktop', 'tablet', 'mixed']

def generate_training_data(n_samples=500):
    """Generate sample training data"""
    data = []
    for i in range(n_samples):
        # Separate generation for positive and negative cases
        # to get a reasonably balanced dataset
        if i < n_samples // 2:
            # Higher adoption cases (tech-savvy, high income)
            age = random.randint(25, 55)
            income = random.randint(60000, 200000)
            digital_usage_score = random.uniform(0.6, 1.0)
            risk_tolerance_score = random.uniform(0.6, 1.0)
            novelty_openness_score = random.uniform(0.6, 1.0)
            adopted = 1
        else:
            # Lower adoption cases (older, lower income, lower tech usage)
            age = random.randint(45, 75)
            income = random.randint(20000, 80000)
            digital_usage_score = random.uniform(0.0, 0.5)
            risk_tolerance_score = random.uniform(0.0, 0.5)
            novelty_openness_score = random.uniform(0.0, 0.5)
            adopted = 0

        row = {
            "age": age,
            "income": income,
            "education_level": random.choice(EDUCATION_LEVELS),
            "occupation_category": random.choice(OCCUPATION_CATEGORIES),
            "region_type": random.choice(REGION_TYPES),
            # Adoption propensity behavioral features
            "digital_usage_score": digital_usage_score,
            "risk_tolerance_score": risk_tolerance_score,
            "price_sensitivity_score": random.uniform(0.0, 1.0),
            "trust_score": random.uniform(0.0, 1.0),
            "novelty_openness_score": novelty_openness_score,
            "switching_resistance_score": random.uniform(0.0, 1.0),
            # Loyalty & adoption speed behavioral features
            "customer_loyalty_score": random.uniform(0.3, 1.0) if adopted == 1 else random.uniform(0.0, 0.6),
            "product_adoption_speed_score": random.uniform(0.5, 1.0) if adopted == 1 else random.uniform(0.0, 0.4),
            "peer_influence_score": random.uniform(0.0, 1.0),
            "brand_affinity_score": random.uniform(0.3, 1.0) if adopted == 1 else random.uniform(0.0, 0.5),
            "recommendation_tendency_score": random.uniform(0.4, 1.0) if adopted == 1 else random.uniform(0.0, 0.4),
            "feature_exploration_tendency": random.uniform(0.5, 1.0) if adopted == 1 else random.uniform(0.0, 0.3),
            # Product interaction features
            "previous_purchase_count": random.randint(3, 25) if adopted == 1 else random.randint(0, 8),
            "average_product_rating": random.uniform(3.5, 5.0) if adopted == 1 else random.uniform(1.0, 3.5),
            "feature_adoption_frequency": random.uniform(0.5, 1.0) if adopted == 1 else random.uniform(0.0, 0.3),
            "customer_lifetime_value_percentile": random.uniform(0.6, 1.0) if adopted == 1 else random.uniform(0.0, 0.4),
            "support_ticket_frequency": random.uniform(0.0, 0.3),
            "product_usage_frequency": random.uniform(0.5, 1.0) if adopted == 1 else random.uniform(0.0, 0.4),
            "competitive_product_exposure": random.uniform(0.0, 1.0),
            "industry_trend_awareness": random.uniform(0.5, 1.0) if adopted == 1 else random.uniform(0.0, 0.5),
            # Demographic features (extended)
            "company_size": random.choice(['medium', 'large', 'enterprise']) if adopted == 1 else random.choice(COMPANY_SIZES),
            "industry_vertical": random.choice(['tech', 'finance']) if adopted == 1 else random.choice(INDUSTRY_VERTICALS),
            "job_role": random.choice(['executive', 'manager', 'specialist']) if adopted == 1 else random.choice(JOB_ROLES),
            # Psychographic features
            "personality_type": random.choice(['innovator', 'early_adopter']) if adopted == 1 else random.choice(PERSONALITY_TYPES),
            "lifestyle_segment": random.choice(['premium', 'mainstream']) if adopted == 1 else random.choice(LIFESTYLE_SEGMENTS),
            "value_alignment_score": random.uniform(0.5, 1.0) if adopted == 1 else random.uniform(0.0, 0.5),
            # Time-based features
            "customer_tenure_months": random.randint(24, 120) if adopted == 1 else random.randint(0, 36),
            "seasonal_activity_score": random.uniform(0.5, 1.0) if adopted == 1 else random.uniform(0.0, 0.6),
            # Technical features
            "primary_device_type": random.choice(['mobile', 'desktop']) if adopted == 1 else random.choice(PRIMARY_DEVICES),
            "technical_proficiency_score": random.uniform(0.5, 1.0) if adopted == 1 else random.uniform(0.0, 0.5),
            "tech_stack_familiarity": random.uniform(0.5, 1.0) if adopted == 1 else random.uniform(0.0, 0.4),
            "historical_adoption": adopted
        }
        data.append(row)
    
    return data

def train_model():
    """Call the training endpoint"""
    try:
        print("=" * 70)
        print("Training SAP Adoption Simulation Model")
        print("=" * 70)
        print()
        
        print("📊 Generating sample training data...")
        training_data = generate_training_data(n_samples=1000)
        print(f"   ✓ Generated {len(training_data)} training samples")
        print()
        
        payload = {
            "data": training_data,
            "n_clusters": 5
        }
        
        print("🚀 Calling training endpoint...")
        response = requests.post(
            f'{API_BASE}/train',
            json=payload,
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            print("   ✓ Training completed successfully!")
            print()
            
            print("📈 Training Metrics:")
            metrics = result.get('metrics', {})
            print(f"   • Data Samples: {metrics.get('n_samples')}")
            print(f"   • Features: {metrics.get('n_features')}")
            print(f"   • Clusters: {metrics.get('n_clusters')}")
            print(f"   • Model Score: {metrics.get('baseline_model_score', 0):.4f}")
            print(f"   • Training Timestamp: {metrics.get('training_timestamp')}")
            print()
            
            if metrics.get('cluster_distribution'):
                print("   Cluster Distribution:")
                for cluster_id, count in metrics['cluster_distribution'].items():
                    print(f"     - Cluster {cluster_id}: {count} samples")
            print()
            
            print("=" * 70)
            print("✅ Model training successful!")
            print("=" * 70)
            print()
            print("Next steps:")
            print("1. Open http://localhost:3000 in your browser")
            print("2. Go to 'Model Status' tab to verify the trained model")
            print("3. Go to 'Phase B: Simulation' to run simulations")
            print()
            
            return True
        else:
            print(f"❌ Training failed with status {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to backend at http://localhost:8000")
        print("   Make sure the backend server is running!")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == '__main__':
    success = train_model()
    exit(0 if success else 1)
