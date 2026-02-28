import { useState } from 'react'
import axios from 'axios'
import './SimulationForm.css'

function SimulationForm({ apiBase, metadata }) {
  const [formData, setFormData] = useState({
    productName: 'Product A',
    value_score: 0.7,
    price_score: 0.5,
    risk_score: 0.3,
    novelty_score: 0.6,
    marketing_score: 0.4,
    brand_score: 0.8,
    compatibility_score: 0.7,
    feature_depth_score: 0.5,
    device_requirement_score: 0.4,
    synthetic_population_size: 50000,
    monte_carlo_iterations: 100,
  })

  const [results, setResults] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const handleInputChange = (e) => {
    const { name, value, type } = e.target
    setFormData((prev) => ({
      ...prev,
      [name]: type === 'number' ? parseFloat(value) : value,
    }))
  }

  const handleSimulation = async () => {
    try {
      setLoading(true)
      setError(null)

      const payload = {
        product_parameters: {
          value_score: formData.value_score,
          price_score: formData.price_score,
          risk_score: formData.risk_score,
          novelty_score: formData.novelty_score,
          marketing_score: formData.marketing_score,
          brand_score: formData.brand_score,
          compatibility_score: formData.compatibility_score,
          feature_depth_score: formData.feature_depth_score,
          device_requirement_score: formData.device_requirement_score,
        },
        synthetic_population_size: formData.synthetic_population_size,
        monte_carlo_iterations: formData.monte_carlo_iterations,
      }

      const response = await axios.post(`${apiBase}/simulate`, payload)
      setResults(response.data)
    } catch (err) {
      console.error('Simulation error:', err)
      setError(
        err.response?.data?.detail ||
          'Simulation failed. Please check the backend logs.'
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="simulation-form">
      <div className="form-grid">
        <div className="form-section">
          <h2>Phase B: Simulation Parameters</h2>

          <div className="form-group">
            <label>Product Name (Label Only)</label>
            <input
              type="text"
              name="productName"
              value={formData.productName}
              onChange={handleInputChange}
              placeholder="e.g., New Product A"
              className="form-input"
            />
          </div>

          <fieldset className="param-fieldset">
            <legend>Product Characteristics (0.0 - 1.0)</legend>

            <div className="slider-group">
              <label>Value Score: {formData.value_score.toFixed(2)}</label>
              <input
                type="range"
                name="value_score"
                min="0"
                max="1"
                step="0.05"
                value={formData.value_score}
                onChange={handleInputChange}
                className="range-input"
              />
            </div>

            <div className="slider-group">
              <label>Price Score: {formData.price_score.toFixed(2)}</label>
              <input
                type="range"
                name="price_score"
                min="0"
                max="1"
                step="0.05"
                value={formData.price_score}
                onChange={handleInputChange}
                className="range-input"
              />
            </div>

            <div className="slider-group">
              <label>Risk Score: {formData.risk_score.toFixed(2)}</label>
              <input
                type="range"
                name="risk_score"
                min="0"
                max="1"
                step="0.05"
                value={formData.risk_score}
                onChange={handleInputChange}
                className="range-input"
              />
            </div>

            <div className="slider-group">
              <label>Novelty Score: {formData.novelty_score.toFixed(2)}</label>
              <input
                type="range"
                name="novelty_score"
                min="0"
                max="1"
                step="0.05"
                value={formData.novelty_score}
                onChange={handleInputChange}
                className="range-input"
              />
            </div>

            <div className="slider-group">
              <label>
                Marketing Score: {formData.marketing_score.toFixed(2)}
              </label>
              <input
                type="range"
                name="marketing_score"
                min="0"
                max="1"
                step="0.05"
                value={formData.marketing_score}
                onChange={handleInputChange}
                className="range-input"
              />
            </div>

            <div className="slider-group">
              <label>Brand Score: {formData.brand_score.toFixed(2)}</label>
              <input
                type="range"
                name="brand_score"
                min="0"
                max="1"
                step="0.05"
                value={formData.brand_score}
                onChange={handleInputChange}
                className="range-input"
              />
            </div>

            <div className="slider-group">
              <label>
                Compatibility Score: {formData.compatibility_score.toFixed(2)}
              </label>
              <input
                type="range"
                name="compatibility_score"
                min="0"
                max="1"
                step="0.05"
                value={formData.compatibility_score}
                onChange={handleInputChange}
                className="range-input"
              />
            </div>

            <div className="slider-group">
              <label>
                Feature Depth Score: {formData.feature_depth_score.toFixed(2)}
              </label>
              <input
                type="range"
                name="feature_depth_score"
                min="0"
                max="1"
                step="0.05"
                value={formData.feature_depth_score}
                onChange={handleInputChange}
                className="range-input"
              />
            </div>

            <div className="slider-group">
              <label>
                Device Requirement Score:{' '}
                {formData.device_requirement_score.toFixed(2)}
              </label>
              <input
                type="range"
                name="device_requirement_score"
                min="0"
                max="1"
                step="0.05"
                value={formData.device_requirement_score}
                onChange={handleInputChange}
                className="range-input"
              />
            </div>
          </fieldset>

          <fieldset className="param-fieldset">
            <legend>Simulation Configuration</legend>

            <div className="form-group">
              <label>Synthetic Population Size</label>
              <input
                type="number"
                name="synthetic_population_size"
                value={formData.synthetic_population_size}
                onChange={handleInputChange}
                min="1000"
                max="500000"
                className="form-input"
              />
              <small>Range: 1,000 - 500,000</small>
            </div>

            <div className="form-group">
              <label>Monte Carlo Iterations</label>
              <input
                type="number"
                name="monte_carlo_iterations"
                value={formData.monte_carlo_iterations}
                onChange={handleInputChange}
                min="10"
                max="10000"
                className="form-input"
              />
              <small>Range: 10 - 10,000</small>
            </div>
          </fieldset>

          <button
            className="btn btn-primary btn-large"
            onClick={handleSimulation}
            disabled={loading}
          >
            {loading ? 'Running Simulation...' : 'Run Simulation'}
          </button>

          {error && <div className="error-box">{error}</div>}
        </div>

        {results && (
          <div className="results-section">
            <h2>Simulation Results</h2>

            <div className="results-grid">
              <div className="result-card highlight">
                <span className="result-label">Baseline Adoption Rate</span>
                <span className="result-value">
                  {(results.baseline_adoption_rate * 100).toFixed(2)}%
                </span>
              </div>

              <div className="result-card highlight">
                <span className="result-label">Adjusted Adoption Rate</span>
                <span className="result-value">
                  {(results.adjusted_adoption_rate * 100).toFixed(2)}%
                </span>
              </div>

              <div className="result-card">
                <span className="result-label">Variance</span>
                <span className="result-value">
                  {results.adoption_variance.toFixed(4)}
                </span>
              </div>

              <div className="result-card">
                <span className="result-label">Confidence Interval (95%)</span>
                <span className="result-value">
                  [{(results.confidence_interval[0] * 100).toFixed(2)}% -{' '}
                  {(results.confidence_interval[1] * 100).toFixed(2)}%]
                </span>
              </div>
            </div>

            {results.cluster_breakdown && (
              <div className="breakdown-section">
                <h3>Per-Cluster Breakdown</h3>
                <div className="cluster-table">
                  <div className="table-header">
                    <div>Cluster</div>
                    <div>Adoption Rate</div>
                    <div>Population Share</div>
                  </div>
                  {results.cluster_breakdown.map((cluster) => (
                    <div key={cluster.cluster_id} className="table-row">
                      <div>{cluster.cluster_id}</div>
                      <div>
                        {(cluster.adoption_rate * 100).toFixed(2)}%
                      </div>
                      <div>
                        {(cluster.population_share * 100).toFixed(2)}%
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {results.top_positive_drivers && (
              <div className="drivers-section">
                <h3>Top Positive Drivers</h3>
                <ul className="driver-list">
                  {results.top_positive_drivers.map((driver, idx) => (
                    <li key={idx} className="positive-driver">
                      <strong>{driver}</strong>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {results.top_negative_drivers && (
              <div className="drivers-section">
                <h3>Top Negative Drivers</h3>
                <ul className="driver-list">
                  {results.top_negative_drivers.map((driver, idx) => (
                    <li key={idx} className="negative-driver">
                      <strong>{driver}</strong>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {results.most_sensitive_cluster && (
              <div className="sensitive-section">
                <h3>Most Sensitive Cluster</h3>
                <p>
                  Cluster <strong>{results.most_sensitive_cluster}</strong> shows
                  the highest sensitivity to product parameter changes.
                </p>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

export default SimulationForm
