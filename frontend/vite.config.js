import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import frappe from 'frappe-ui/vite'

export default defineConfig({
  plugins: [frappe({ frappeProxy: false, buildConfig: false, jinjaBootData: false }), vue()],
  server: {
    proxy: {
      '^/(generate|engine|health|metrics|cache|docs|openapi.json)': 'http://127.0.0.1:8000',
    },
  },
})
