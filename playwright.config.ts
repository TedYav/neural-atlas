import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './tests',
  testMatch: '**/*.spec.ts',
  use: {
    viewport: { width: 1366, height: 820 },
    reducedMotion: 'reduce',
    screenshot: 'only-on-failure',
  },
  workers: 1,
  reporter: 'list',
})
