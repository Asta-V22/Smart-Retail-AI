import { NavLink } from 'react-router-dom';

export function Navigation() {
  const routes = [
    { path: '/', label: 'Dashboard' },
    { path: '/chatbot', label: 'Chatbot' },
    { path: '/vision/product', label: 'Product Classification' },
    { path: '/vision/face', label: 'Face Recognition' },
    { path: '/nlp/sentiment', label: 'Sentiment Analysis' },
  ];

  return (
    <nav className="sidebar">
      <h2>Smart Retail</h2>
      <ul>
        {routes.map((r) => (
          <li key={r.path}>
            <NavLink
              to={r.path}
              className={({ isActive }) => (isActive ? 'active' : '')}
            >
              {r.label}
            </NavLink>
          </li>
        ))}
      </ul>
    </nav>
  );
}
