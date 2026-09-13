import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// Backend (`transitforge serve`) runs on :8000 -- proxy REST + WS calls there in dev so
// `npm run dev` gets real HMR against a real live evolve.db, no rebuild-per-iteration loop.
// Production build output goes straight into serve/static/, which serve/app.py's existing
// StaticFiles(html=True) mount already serves with zero backend changes.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      // ws: true is required here -- /runs/{id}/stream is a WebSocket upgrade, not plain HTTP.
      '/runs': { target: 'http://127.0.0.1:8000', ws: true },
      '/candidates': 'http://127.0.0.1:8000',
      '/stars': 'http://127.0.0.1:8000',
    },
  },
  build: {
    outDir: '../src/transitforge/serve/static',
    emptyOutDir: true,
  },
})
