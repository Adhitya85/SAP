import { useState } from 'react'
import './ModelStatus.css'

function ModelStatus({ metadata, loading, onRefresh }) {
  const isTrained = metadata?.model_status === 'trained'

  return (
    <div className="model-status">
      <div className="status-card">
        <div className="status-header">
          <h2>Model Status</h2>
          <button
            className="refresh-button"
            onClick={onRefresh}
            disabled={loading}
          >
            {loading ? 'Refreshing...' : 'Refresh'}
          </button>
        </div>

        <div className={`status-indicator ${isTrained ? 'trained' : 'not-trained'}`}>
          <div className="status-badge">
            {isTrained ? '✓ Trained' : '○ Not Trained'}
          </div>
          <p className="status-description">
            {isTrained
              ? 'Model is ready for simulation'
              : 'No trained model found. Run Phase A training first.'}
          </p>
        </div>

        {metadata && isTrained && (
          <div className="metadata-grid">
            <div className="metadata-item">
              <label>Training Timestamp</label>
              <code>{metadata.training_timestamp}</code>
            </div>

            <div className="metadata-item">
              <label>Number of Clusters</label>
              <code>{metadata.cluster_count}</code>
            </div>

            <div className="metadata-item">
              <label>Schema Version</label>
              <code>{metadata.schema_version}</code>
            </div>

            <div className="metadata-item full-width">
              <label>Features ({metadata.feature_list?.length || 0})</label>
              <div className="feature-list">
                {metadata.feature_list?.map((feature, idx) => (
                  <span key={idx} className="feature-tag">
                    {feature}
                  </span>
                ))}
              </div>
            </div>

            {metadata.alpha_weights && (
              <div className="metadata-item full-width">
                <label>Alpha Weights (Sensitivity Drivers)</label>
                <div className="weights-grid">
                  {Object.entries(metadata.alpha_weights).map(([key, value]) => (
                    <div key={key} className="weight-item">
                      <span className="weight-key">{key}</span>
                      <span className="weight-value">{value.toFixed(4)}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {!isTrained && (
          <div className="info-box">
            <h3>Getting Started</h3>
            <ol>
              <li>Go to <strong>Phase A: Training</strong> tab</li>
              <li>Upload or use sample data to train the model</li>
              <li>Once training completes, return here to verify status</li>
              <li>Then use <strong>Phase B: Simulation</strong> to run simulations</li>
            </ol>
          </div>
        )}
      </div>
    </div>
  )
}

export default ModelStatus
