# iSpy FRC documentation site

This folder contains the Docusaurus site for iSpy. The Python runtime is in the parent repository; run these commands from `iSpy-Docs/`, not from the repository root.

## Run locally

Use Node.js 24 or newer, then install the exact dependencies from the lockfile and start the development server:

```powershell
npm ci
npm start
```

Open `http://localhost:3000/iSpy-FRC`. Most page and style changes reload in the browser. Stop the server with `Ctrl+C`.

## Edit the docs

- Project documentation pages live in `docs/` as Markdown or MDX.
- The sidebar order and categories are in `sidebars.js`.
- The home page is `src/pages/index.js`; its page-specific styles are in `src/pages/index.module.css`.
- Shared site styling is in `src/css/custom.css`.
- Files placed in `static/` are served from the site root. For example, `static/img/robot.png` is referenced as `img/robot.png` in Docusaurus config.

Use relative doc links such as `./calibration` between pages. Docusaurus applies the correct local or deployed base path for internal links.

## Deployment

The configured production site is hosted on GitHub Pages under `/iSpy-FRC/`.Deployment is normally handled by the repository's GitHub workflow; do not run `npm run deploy`

## Offline copy for the iSpy web app

A built copy of this site is committed at `iSpy/web/static/offline_docs/` and served by iSpy at `/offline-docs`. Because it is tracked in git, a normal `git pull` updates the offline docs along with the runtime code — no Node.js needed on the robot.

The offline copy is only available on performance levels 3 (Smooth) and 4 (Full Features). On lower levels the About page links to the published site instead.

After changing anything in this folder, rebuild the offline copy from the repository root and commit the regenerated files:

```powershell
python tools/build_offline_docs.py
```

This uses `ISPY_DOCS_BASE_URL=/offline-docs/` so links keep working from the web app, while the GitHub Pages deployment remains at `/iSpy-FRC/`.
