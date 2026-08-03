import { useState, useEffect } from 'react';
import { PieChart, Pie, Cell, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import './index.css';

const API_BASE = 'http://127.0.0.1:8000';
const API_KEY = import.meta.env.VITE_API_KEY || '';

const COLORS = ['#4CAF50', '#F44336', '#9E9E9E']; // Pos, Neg, Neu

function App() {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch(`${API_BASE}/dashboard/stats`, {
      headers: {
        'X-API-Key': API_KEY,
      }
    })
      .then(res => {
        if (!res.ok) throw new Error('Failed to fetch stats');
        return res.json();
      })
      .then(data => {
        setStats(data);
        setLoading(false);
      })
      .catch(err => {
        setError(err.message);
        setLoading(false);
      });
  }, []);

  if (loading) return <div className="loading">Loading Dashboard...</div>;
  if (error) return <div className="error">Error: {error}</div>;

  // Format sentiment data for Recharts
  const sentimentData = stats.sentiment_breakdown ? [
    { name: 'Positive', value: stats.sentiment_breakdown.Positive || 0 },
    { name: 'Negative', value: stats.sentiment_breakdown.Negative || 0 },
    { name: 'Neutral', value: stats.sentiment_breakdown.Neutral || 0 },
  ].filter(d => d.value > 0) : [];

  return (
    <div className="dashboard">
      <header>
        <h1>Smart Retail & Customer Intelligence</h1>
        <p>Live Dashboard</p>
      </header>

      <div className="summary-cards">
        <div className="card">
          <h3>Total Visits</h3>
          <p className="big-number">{stats.total_visits}</p>
        </div>
        <div className="card">
          <h3>Unique Customers</h3>
          <p className="big-number">{stats.unique_customers}</p>
        </div>
      </div>

      <div className="main-content">
        <div className="chart-section card">
          <h3>Sentiment Breakdown</h3>
          {sentimentData.length > 0 ? (
            <div className="chart-container">
              <ResponsiveContainer width="100%" height={300}>
                <PieChart>
                  <Pie
                    data={sentimentData}
                    cx="50%"
                    cy="50%"
                    innerRadius={60}
                    outerRadius={80}
                    paddingAngle={5}
                    dataKey="value"
                  >
                    {sentimentData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p>No sentiment data available.</p>
          )}
        </div>

        <div className="table-section card">
          <h3>Recent Visits</h3>
          {stats.recent_visits && stats.recent_visits.length > 0 ? (
            <table>
              <thead>
                <tr>
                  <th>Customer ID</th>
                  <th>Timestamp</th>
                </tr>
              </thead>
              <tbody>
                {stats.recent_visits.slice().reverse().map((visit, idx) => (
                  <tr key={idx}>
                    <td>
                      {visit.customer_id === 'new_visitor' 
                        ? <span className="badge new">New Visitor</span>
                        : <span className="badge returning">{visit.customer_id}</span>
                      }
                    </td>
                    <td>{new Date(visit.timestamp).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p>No recent visits.</p>
          )}
        </div>
      </div>
    </div>
  );
}

export default App;
