import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { resolve } from 'path'
import { fileURLToPath } from 'url'

const configDir = fileURLToPath(new URL('.', import.meta.url))

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // Same-origin /api -> local FastAPI demo backend (uvicorn backend.app.demo_main:app --port 8000)
    proxy: {
      '/api': {
        target: process.env.URBANFLOW_API_TARGET || 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
    fs: {
      allow: [resolve(configDir, '..')],
    },
  },
})
