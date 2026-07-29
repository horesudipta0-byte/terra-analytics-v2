/**
 * Browser entry point for Terra Analytics V2.
 * Loads global Tailwind styling and mounts the application shell.
 */
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './styles.css'
import App from './App'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
