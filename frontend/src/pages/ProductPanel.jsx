import { useState } from 'react';
import { fetchApi } from '../api';

export function ProductPanel() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const handleFileChange = (e) => {
    const selected = e.target.files[0];
    if (selected) {
      setFile(selected);
      setPreviewUrl(URL.createObjectURL(selected));
      setResult(null);
      setError(null);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!file) return;

    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append('image', file);

    try {
      const data = await fetchApi('/classify-product', {
        method: 'POST',
        body: formData,
        headers: {} 
      });
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="panel">
      <h2>Product Classification</h2>
      <p>Upload a product image to classify it into one of 5 categories.</p>
      
      {error && <div className="error-banner">{error}</div>}

      <div className="split-view">
        <form onSubmit={handleSubmit} className="upload-form card">
          <input type="file" accept="image/jpeg, image/png" onChange={handleFileChange} disabled={loading} />
          {previewUrl && (
            <div className="image-preview">
              <img src={previewUrl} alt="Preview" />
            </div>
          )}
          <button type="submit" disabled={!file || loading}>
            {loading ? 'Classifying...' : 'Classify Image'}
          </button>
        </form>

        {result && (
          <div className="result-card card">
            <h3>Classification Result</h3>
            <div className="result-metric">
              <span className="label">Category:</span>
              <span className="value category">{result.category}</span>
            </div>
            <div className="result-metric">
              <span className="label">Confidence:</span>
              <span className="value">{(result.confidence * 100).toFixed(1)}%</span>
            </div>
            <div className="confidence-bar-bg">
              <div 
                className="confidence-bar-fill" 
                style={{ width: `${result.confidence * 100}%` }}
              ></div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
