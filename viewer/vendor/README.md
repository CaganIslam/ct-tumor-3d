# Vendored browser modules

NiiVue 0.69.0 and the modules it imports, as cdn.jsdelivr.net serves them (`/npm/<package>@<version>/+esm`,
bundled ES modules whose imports point to `/npm/...`). `src/review_server.py` serves this folder at `/npm/`,
so `viewer/review.html` loads NiiVue from the laptop and the page works without internet; it falls back to
the CDN only if this folder is missing.

| Package | Version | License |
|---|---|---|
| @niivue/niivue | 0.69.0 | BSD-2-Clause |
| gl-matrix | 3.4.4 | MIT |
| nifti-reader-js | 0.8.0 | MIT |
| fflate | 0.8.2, 0.8.3 | MIT |
| zarrita | 0.5.4 | MIT |
| @zarrita/storage | 0.1.4 | MIT |
| numcodecs | 0.3.2 | MIT |
| @lukeed/uuid | 2.0.1 | MIT |
| @ungap/structured-clone | 1.3.1 | ISC |
| array-equal | 1.0.2 | MIT |

Each package folder holds its `LICENSE`. To update, fetch `https://cdn.jsdelivr.net/npm/@niivue/niivue@<version>/+esm`
and, recursively, every `/npm/...` module it imports, keeping the same paths, and change the version in
`viewer/review.html`.
