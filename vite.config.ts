import { defineConfig } from 'vite'
import { viteSingleFile } from 'vite-plugin-singlefile'

export default defineConfig({
  base: './',
  // The standalone page has no external module graph to preload.
  build: { modulePreload: { polyfill: false } },
  plugins: [viteSingleFile()],
})
