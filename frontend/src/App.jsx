import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { Navigation } from './components/Navigation';
import { Dashboard } from './pages/Dashboard';
import { ChatbotPanel } from './pages/ChatbotPanel';
import { ProductPanel } from './pages/ProductPanel';
import { FacePanel } from './pages/FacePanel';
import { SentimentPanel } from './pages/SentimentPanel';
import './index.css';

function App() {
  return (
    <BrowserRouter>
      <div className="app-container">
        <Navigation />
        <main className="content">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/chatbot" element={<ChatbotPanel />} />
            <Route path="/vision/product" element={<ProductPanel />} />
            <Route path="/vision/face" element={<FacePanel />} />
            <Route path="/nlp/sentiment" element={<SentimentPanel />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}

export default App;
