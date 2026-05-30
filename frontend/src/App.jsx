import { useState } from 'react'
import './index.css'

function App() {
  const [text, setText] = useState('')
  const [question, setQuestion] = useState('')
  const [loading, setLoading] = useState({ sentiment: false, summarize: false, ner: false, qa: false })
  const [results, setResults] = useState({ sentiment: null, summary: null, ner: null, qa: null })
  const [error, setError] = useState(null)

  const handleAction = async (actionType) => {
    if (!text.trim()) {
      setError('Please enter some text first.')
      return
    }
    
    if (actionType === 'qa' && !question.trim()) {
      setError('Please enter a question to ask.')
      return
    }

    setError(null)
    setLoading(prev => ({ ...prev, [actionType]: true }))

    try {
      const endpoint = `/api/${actionType}`
      const body = actionType === 'qa' 
        ? { context: text, question: question } 
        : { text: text }

      const response = await fetch(`http://localhost:8000${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      })

      const data = await response.json()
      
      if (!response.ok) {
        throw new Error(data.detail || 'Something went wrong')
      }

      setResults(prev => ({
        ...prev,
        [actionType]: data.data
      }))
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(prev => ({ ...prev, [actionType]: false }))
    }
  }

  const anyLoading = Object.values(loading).some(v => v);

  return (
    <div className="app-container">
      <header>
        <h1>NeuroText</h1>
        <p className="subtitle">Advanced NLP Analysis Studio</p>
      </header>

      <main className="glass-panel">
        <div className="input-group">
          <textarea
            placeholder="Paste your text here for analysis..."
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
        </div>
        
        <div className="input-group">
          <input
            type="text"
            className="question-input"
            placeholder="Ask a question about the text (for Q&A)..."
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
          />
        </div>
        
        {error && <div style={{color: '#ff4757', marginBottom: '1rem', textAlign: 'center'}}>{error}</div>}

        <div className="action-buttons">
          <button onClick={() => handleAction('sentiment')} disabled={anyLoading}>
            {loading.sentiment ? <span className="loader"></span> : 'Sentiment'}
          </button>
          
          <button onClick={() => handleAction('summarize')} disabled={anyLoading}>
            {loading.summarize ? <span className="loader"></span> : 'Summarize'}
          </button>

          <button onClick={() => handleAction('ner')} disabled={anyLoading}>
            {loading.ner ? <span className="loader"></span> : 'Extract Entities'}
          </button>

          <button onClick={() => handleAction('qa')} disabled={anyLoading}>
            {loading.qa ? <span className="loader"></span> : 'Answer Question'}
          </button>
        </div>

        {(results.sentiment || results.summary || results.ner || results.qa) && (
          <div className="results">
            {results.sentiment && (
              <div className="result-card">
                <h3>Sentiment Analysis</h3>
                <span className={`sentiment-badge ${results.sentiment.label.toLowerCase()}`}>
                  {results.sentiment.label} ({(results.sentiment.score * 100).toFixed(1)}%)
                </span>
              </div>
            )}
            
            {results.summary && (
              <div className="result-card">
                <h3>Executive Summary</h3>
                <p>{results.summary.summary}</p>
              </div>
            )}

            {results.ner && (
              <div className="result-card">
                <h3>Named Entities</h3>
                <div className="entities-container">
                  {results.ner.entities.length > 0 ? results.ner.entities.map((e, idx) => (
                    <span key={idx} className={`entity-badge ${e.entity}`}>
                      <span className="entity-word">{e.word}</span>
                      <span className="entity-label">{e.entity}</span>
                    </span>
                  )) : <p>No named entities found.</p>}
                </div>
              </div>
            )}

            {results.qa && (
              <div className="result-card">
                <h3>Q&A Answer</h3>
                <p className="qa-answer">{results.qa.answer}</p>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  )
}

export default App
