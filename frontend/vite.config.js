import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import frappe from 'frappe-ui/vite'

export default defineConfig({
  plugins: [frappe({ frappeProxy: false, buildConfig: false, jinjaBootData: false }), vue()],
  server: {
    fs: {
      allow: ['.', '../benchmarks/admission-m4-mps.json', '../benchmarks/paged-sharing-m4-mps.json'],
    },
    proxy: {
      '^/(generate|engine|health|metrics|cache|docs|openapi.json)': 'http://127.0.0.1:8000',
    },
  },
})
