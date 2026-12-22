import { readdirSync } from 'node:fs'
import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import frappe from 'frappe-ui/vite'

export default defineConfig({
  plugins: [frappe({ frappeProxy: false, buildConfig: false, jinjaBootData: false }), vue()],
  server: {
    fs: {
      allow: ['.', ...readdirSync(new URL('../benchmarks/', import.meta.url))
        .filter(name => /-m4-(cpu|mps)\.json$/.test(name)).map(name => '../benchmarks/' + name)],
    },
    proxy: {
      '^/(generate|engine|health|metrics|cache|docs|openapi.json)': 'http://127.0.0.1:8000',
    },
  },
})
