import { useState, useEffect } from 'react'
import axios from 'axios'
import TrainingForm from './components/TrainingForm'
import SimulationForm from './components/SimulationForm'
import ModelStatus from './components/ModelStatus'
import './App.css'

const API_BASE = 'http://localhost:8000'

function App() {
  const [activeTab, setActiveTab] = useState('status')
  const [modelMetadata, setModelMetadata] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetchModelMetadata()
  }, [])

  const fetchModelMetadata = async () => {
    try {
      setLoading(true)
      const response = await axios.get(`${API_BASE}/model-metadata`)
      setModelMetadata(response.data)
      setError(null)
    } catch (err) {
      console.error('Error fetching model metadata:', err)
      setError('Failed to fetch model status')
    } finally {
      setLoading(false)
    }
  }

  const handleTrainingComplete = () => {
    fetchModelMetadata()
    setActiveTab('simulate')
  }

  return (
    <div className="app">
      <header className="app-header">
        <div className="header-content">
          <h1>Persona-Based Adoption Simulation</h1>
          <p>Enterprise-Grade Two-Phase Probabilistic Platform</p>
        </div>
      </header>

      <nav className="app-nav">
        <button
          className={`nav-button ${activeTab === 'status' ? 'active' : ''}`}
          onClick={() => setActiveTab('status')}
        >
          Model Status
        </button>
        <button
          className={`nav-button ${activeTab === 'train' ? 'active' : ''}`}
          onClick={() => setActiveTab('train')}
        >
          Phase A: Training
        </button>
        <button
          className={`nav-button ${activeTab === 'simulate' ? 'active' : ''}`}
          onClick={() => setActiveTab('simulate')}
          disabled={!modelMetadata || modelMetadata.model_status === 'not_trained'}
        >
          Phase B: Simulation
        </button>
      </nav>

      <main className="app-content">
        {error && <div className="error-banner">{error}</div>}

        {activeTab === 'status' && (
          <ModelStatus
            metadata={modelMetadata}
            loading={loading}
            onRefresh={fetchModelMetadata}
          />
        )}

        {activeTab === 'train' && (
          <TrainingForm
            apiBase={API_BASE}
            onComplete={handleTrainingComplete}
          />
        )}

        {activeTab === 'simulate' && modelMetadata && (
          <SimulationForm
            apiBase={API_BASE}
            metadata={modelMetadata}
          />
        )}
      </main>
    </div>
  )
}

export default App
