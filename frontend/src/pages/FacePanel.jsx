import { useState } from 'react';
import { fetchApi } from '../api';

export function FacePanel() {
  const [regFile, setRegFile] = useState(null);
  const [regName, setRegName] = useState('');
  const [regLoading, setRegLoading] = useState(false);
  const [regError, setRegError] = useState(null);
  const [regSuccess, setRegSuccess] = useState(false);

  const [recFile, setRecFile] = useState(null);
  const [recLoading, setRecLoading] = useState(false);
  const [recError, setRecError] = useState(null);
  const [recResult, setRecResult] = useState(null);

  const handleRegister = async (e) => {
    e.preventDefault();
    if (!regFile || !regName.trim()) return;

    setRegLoading(true);
    setRegError(null);
    setRegSuccess(false);

    const formData = new FormData();
    formData.append('image', regFile);
    formData.append('customer_name', regName.trim());

    try {
      await fetchApi('/register-face', {
        method: 'POST',
        body: formData,
        headers: {} // let browser set content-type for formData
      });
      setRegSuccess(true);
      setRegFile(null);
      setRegName('');
      e.target.reset();
    } catch (err) {
      setRegError(err.message);
    } finally {
      setRegLoading(false);
    }
  };

  const handleRecognize = async (e) => {
    e.preventDefault();
    if (!recFile) return;

    setRecLoading(true);
    setRecError(null);
    setRecResult(null);

    const formData = new FormData();
    formData.append('image', recFile);

    try {
      const data = await fetchApi('/recognize-face', {
        method: 'POST',
        body: formData,
        headers: {}
      });
      setRecResult(data);
    } catch (err) {
      setRecError(err.message);
    } finally {
      setRecLoading(false);
    }
  };

  return (
    <div className="panel">
      <h2>Face Recognition</h2>
      <div className="split-view">
        
        {/* Register Section */}
        <div className="card">
          <h3>Register New Customer</h3>
          {regError && <div className="error-banner">{regError}</div>}
          {regSuccess && <div className="success-banner">Successfully registered!</div>}
          
          <form onSubmit={handleRegister} className="form-vertical">
            <div className="form-group">
              <label>Customer Name</label>
              <input 
                type="text" 
                value={regName} 
                onChange={e => setRegName(e.target.value)} 
                disabled={regLoading}
                placeholder="Jane Doe"
              />
            </div>
            <div className="form-group">
              <label>Face Image</label>
              <input 
                type="file" 
                accept="image/jpeg, image/png" 
                onChange={e => setRegFile(e.target.files[0])} 
                disabled={regLoading}
              />
            </div>
            <button type="submit" disabled={!regFile || !regName.trim() || regLoading}>
              {regLoading ? 'Registering...' : 'Register'}
            </button>
          </form>
        </div>

        {/* Recognize Section */}
        <div className="card">
          <h3>Recognize Customer</h3>
          {recError && <div className="error-banner">{recError}</div>}
          
          <form onSubmit={handleRecognize} className="form-vertical">
            <div className="form-group">
              <label>Store Camera Image</label>
              <input 
                type="file" 
                accept="image/jpeg, image/png" 
                onChange={e => setRecFile(e.target.files[0])} 
                disabled={recLoading}
              />
            </div>
            <button type="submit" disabled={!recFile || recLoading}>
              {recLoading ? 'Scanning...' : 'Recognize'}
            </button>
          </form>

          {recResult && (
            <div className="result-area mt-4">
              {recResult.status === 'recognized' ? (
                <div className="alert success">
                  <strong>Recognized:</strong> {recResult.customer_id}
                  <div className="small-text mt-2">Time: {new Date(recResult.timestamp).toLocaleString()}</div>
                </div>
              ) : recResult.status === 'new_visitor' ? (
                <div className="alert info">
                  <strong>New Visitor Detected</strong>
                  <div className="small-text mt-2">Face logged but not recognized in database.</div>
                </div>
              ) : (
                <div className="alert warning">
                  <strong>No Face Detected</strong>
                </div>
              )}
            </div>
          )}
        </div>
        
      </div>
    </div>
  );
}
