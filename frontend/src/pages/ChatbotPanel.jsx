import { useState } from 'react';
import { fetchApi } from '../api';

export function ChatbotPanel() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleSend = async (e) => {
    e.preventDefault();
    if (!input.trim()) return;

    const userMsg = input.trim();
    setMessages(prev => [...prev, { text: userMsg, sender: 'user' }]);
    setInput('');
    setLoading(true);
    setError(null);

    try {
      const data = await fetchApi('/chatbot', {
        method: 'POST',
        body: { message: userMsg },
      });
      setMessages(prev => [
        ...prev, 
        { 
          text: data.reply || data.response, 
          sender: 'bot', 
          intent: data.intent, 
          confidence: data.confidence,
          method: data.method 
        }
      ]);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="panel">
      <h2>Chatbot</h2>
      {error && <div className="error-banner">{error}</div>}
      
      <div className="chat-window">
        <div className="messages">
          {messages.length === 0 && <p className="placeholder">Say hello!</p>}
          {messages.map((msg, idx) => (
            <div key={idx} className={`message ${msg.sender}`}>
              <div className="bubble">{msg.text}</div>
              {msg.sender === 'bot' && (
                <div className="meta">
                  intent: {msg.intent} | conf: {msg.confidence?.toFixed(2)} | method: {msg.method}
                </div>
              )}
            </div>
          ))}
          {loading && <div className="message bot"><div className="bubble typing">...</div></div>}
        </div>
        
        <form onSubmit={handleSend} className="chat-input-form">
          <input 
            type="text" 
            value={input} 
            onChange={(e) => setInput(e.target.value)} 
            placeholder="Type your message..."
            disabled={loading}
          />
          <button type="submit" disabled={loading || !input.trim()}>Send</button>
        </form>
      </div>
    </div>
  );
}
