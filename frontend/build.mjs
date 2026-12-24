/**
 * Pure-WASM + JS frontend bundler (esbuild-wasm + tailwindcss).
 * Avoids unsigned native .node binaries that Windows Smart App Control blocks.
 */
import * as esbuild from 'esbuild-wasm'
import { execSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

const distDir = path.resolve('dist')
fs.mkdirSync(distDir, { recursive: true })

console.log('[build] Bundling React + TypeScript with esbuild-wasm...')
await esbuild.build({
  entryPoints: ['src/main.tsx'],
  bundle: true,
  minify: true,
  sourcemap: false,
  format: 'esm',
  target: ['es2020'],
  jsx: 'automatic',
  outfile: 'dist/app.js',
  define: {
    'process.env.NODE_ENV': '"production"',
  },
  plugins: [
    {
      name: 'ignore-css',
      setup(build) {
        // Tailwind CLI compiles src/index.css -> dist/app.css directly
        build.onLoad({ filter: /\.css$/ }, () => ({ contents: '', loader: 'js' }))
      },
    },
  ],
})

console.log('[build] Compiling Tailwind CSS...')
execSync('npx tailwindcss -i ./src/index.css -o ./dist/app.css --minify', { stdio: 'inherit' })

const stamp = Date.now()
const html = `<!doctype html>
<html lang="en" class="dark">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>VerifyURL — De-Biased Phishing URL Checker</title>
    <link rel="preconnect" href="https://fonts.googleapis.com" />
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
    <link rel="stylesheet" href="/app.css?v=${stamp}" />
  </head>
  <body class="bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100 antialiased selection:bg-indigo-500/30">
    <div id="root"></div>
    <script type="module" src="/app.js?v=${stamp}"></script>
  </body>
</html>
`
fs.writeFileSync(path.join(distDir, 'index.html'), html, 'utf-8')
console.log('[build] Done -> frontend/dist/{index.html, app.js, app.css}')
