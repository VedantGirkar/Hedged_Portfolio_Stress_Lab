import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// dev: the API runs on 8000 (uv run uvicorn api:app --port 8000)
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { '/api': 'http://127.0.0.1:8000' } },
})
