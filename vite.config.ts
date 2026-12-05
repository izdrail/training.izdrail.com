import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [vue()],
  server: { port: 1420, strictPort: true },
  build: { outDir: 'dist' },
  test: {
    environment: 'jsdom',
    globals: true,
  },
})
