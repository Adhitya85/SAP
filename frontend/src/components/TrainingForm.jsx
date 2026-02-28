import { useState } from 'react'
import axios from 'axios'
import './TrainingForm.css'

function TrainingForm({ apiBase, onComplete }) {
  const [loading, setLoading] = useState(false)
  const [success, setSuccess] = useState(false)
  const [error, setError] = useState(null)
  const [metrics, setMetrics] = useState(null)

  const handleTraining = async () => {
    try {
      setLoading(true)
      setError(null)
      setSuccess(false)

      const response = await axios.post(`${apiBase}/train`)
      setMetrics(response.data.metrics)
      setSuccess(true)

      setTimeout(() => {
        onComplete()
      }, 2000)
    } catch (err) {
      console.error('Training error:', err)
      setError(
        err.response?.data?.detail ||
          'Training failed. Please check the backend logs.'
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="training-form">
      <div className="form-card">
        <h2>Phase A: Training Pipeline</h2>
        <p className="form-description">
          Train the persona-based model on historical product adoption data.
        </p>

        <div className="training-info">
          <h3>What happens during training?</h3>
          <ul>
            <li>
              <strong>Data Preprocessing:</strong> Load and normalize historical
              adoption data
            </li>
            <li>
              <strong>Persona Extraction:</strong> Run KMeans clustering to
              identify customer personas
            </li>
            <li>
              <strong>Baseline Model:</strong> Train logistic regression on
              historical adoption patterns
            </li>
            <li>
              <strong>Artifact Persistence:</strong> Save all models and metadata
              for simulation phase
            </li>
          </ul>
        </div>

        <div className="form-actions">
          <button
            className="btn btn-primary btn-large"
            onClick={handleTraining}
            disabled={loading}
          >
            {loading ? 'Training in progress...' : 'Start Training'}
          </button>
        </div>

        {error && <div className="error-box">{error}</div>}

        {success && metrics && (
          <div className="success-box">
            <h3>✓ Training Completed Successfully!</h3>
            <div className="metrics-grid">
              <div className="metric-card">
                <span className="metric-label">Data Samples</span>
                <span className="metric-value">{metrics.n_samples}</span>
              </div>
              <div className="metric-card">
                <span className="metric-label">Features</span>
                <span className="metric-value">{metrics.n_features}</span>
              </div>
              <div className="metric-card">
                <span className="metric-label">Clusters</span>
                <span className="metric-value">{metrics.n_clusters}</span>
              </div>
              <div className="metric-card">
                <span className="metric-label">Model Score</span>
                <span className="metric-value">
                  {metrics.baseline_model_score.toFixed(4)}
                </span>
              </div>
            </div>

            {metrics.cluster_distribution && (
              <div className="distribution-section">
                <h4>Cluster Distribution</h4>
                <div className="cluster-bars">
                  {Object.entries(metrics.cluster_distribution).map(
                    ([clusterId, count]) => {
                      const maxCount = Math.max(
                        ...Object.values(metrics.cluster_distribution)
                      )
                      const percentage = (count / maxCount) * 100
                      return (
                        <div key={clusterId} className="cluster-bar-item">
                          <div className="cluster-bar-label">
                            Cluster {clusterId}
                          </div>
                          <div className="cluster-bar-container">
                            <div
                              className="cluster-bar-fill"
                              style={{ width: `${percentage}%` }}
                            >
                              <span className="cluster-bar-count">{count}</span>
                            </div>
                          </div>
                        </div>
                      )
                    }
                  )}
                </div>
              </div>
            )}

            <p className="success-message">
              Model is ready! Redirecting to simulation...
            </p>
          </div>
        )}

        {!success && !error && !metrics && (
          <div className="info-box">
            <h3>Requirements</h3>
            <p>
              Training requires historical product adoption data. The system will
              use sample data from the data repository if no custom data is
              provided.
            </p>
          </div>
        )}
      </div>
    </div>
  )
}

export default TrainingForm
