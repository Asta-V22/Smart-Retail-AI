import { useState } from 'react';
import { fetchApi } from '../api';

export function SentimentPanel() {
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!text.trim()) return;

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const data = await fetchApi('/analyze-sentiment', {
        method: 'POST',
        body: { text: text.trim() },
      });
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const getLabelColor = (label) => {
    switch (label) {
      case 'Positive': return '#4CAF50';
      case 'Negative': return '#F44336';
      case 'Neutral': return '#9E9E9E';
      default: return '#333';
    }
  };

  return (
    <div className="panel">
      <h2>Sentiment Analysis</h2>
      <p>Analyze the sentiment of a customer review or chat message. Submitting will update the Live Dashboard stats.</p>
      
      {error && <div className="error-banner">{error}</div>}

      <div className="card max-w-2xl">
        <form onSubmit={handleSubmit} className="form-vertical">
          <div className="form-group">
            <textarea 
              value={text} 
              onChange={e => setText(e.target.value)}
              disabled={loading}
              placeholder="The product quality was amazing, highly recommended!"
              rows={4}
            />
          </div>
          <button type="submit" disabled={!text.trim() || loading}>
            {loading ? 'Analyzing...' : 'Analyze Sentiment'}
          </button>
        </form>

        {result && (
          <div className="result-area mt-4" style={{ borderLeft: `4px solid ${getLabelColor(result.label)}`, paddingLeft: '1rem' }}>
            <h3 style={{ margin: '0 0 0.5rem 0', color: getLabelColor(result.label) }}>
              {result.label}
            </h3>
            <div>Confidence: {(result.confidence * 100).toFixed(1)}%</div>
          </div>
        )}
      </div>
    </div>
  );
}
