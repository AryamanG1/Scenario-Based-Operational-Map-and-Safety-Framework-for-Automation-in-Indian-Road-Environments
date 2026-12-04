# Deploying the ODD map (Cloudflare Pages)

The map is static. The only server part is a small function that adds your
TomTom key to TomTom requests, so the key is never in the page.

```
deploy/
  build.sh                        copies dashboard/ into public/ with a keyless config.js
  functions/api/tomtom/[[path]].js  the key-adding proxy (runs on Cloudflare)
  public/                         build output, what gets uploaded (not committed)
```

## First time

Run these from `project/deploy`. You need a free Cloudflare account, and Node
(already installed).

```bash
./build.sh
npx wrangler login
npx wrangler pages project create odd-readiness-map --production-branch main
npx wrangler pages secret put TOMTOM_API_KEY --project-name odd-readiness-map
npx wrangler pages deploy public --project-name odd-readiness-map --branch main
```

`wrangler login` opens your browser. `secret put` asks you to paste the key.
The site is then at `https://odd-readiness-map.pages.dev`. Change the name in
all three commands if you like; it becomes the address.

## Updating the site

```bash
./build.sh && npx wrangler pages deploy public --project-name odd-readiness-map --branch main
```

## Changing the key

Run the `secret put` command again, then deploy again.

## Test locally before deploying (optional)

```bash
echo 'TOMTOM_API_KEY=your_key_here' > .dev.vars   # gitignored
./build.sh && npx wrangler pages dev public
```

Then open http://localhost:8788.

## What the proxy allows

* Only the five TomTom endpoints the map uses: traffic and incident tiles,
  map tiles for road names, flow segment data, and reverse geocoding.
* Only requests from the site itself. A page on another website can't use it.
* Responses are cached for 2 minutes (traffic) or 1 day (names), so visitors
  looking at the same area share one TomTom request.

Your TomTom free allowance is still shared by every visitor. Check
Dashboard, then API usage, on developer.tomtom.com after demos.

## Always pass `--branch main`

Without it, wrangler names the deployment after the git branch you are on
(e.g. `aryaman-gpu-changes`) and makes it a Preview. Preview deployments do
not get the Production secret, so the proxy answers HTTP 500 and the map shows
"Traffic tiles unavailable". The live site is the Production one at
`https://odd-readiness-map.pages.dev`.
