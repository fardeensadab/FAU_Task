# Project website

A static site (plain HTML, CSS and JavaScript, no build step) that presents the results, figures, video clips
and the digital twin. Hosted on Vercel; deployed automatically from GitHub. Two tabs in the top bar link the two
pages:

```
website/
  index.html          Computer Vision Task: 2019 and 2025 results (text, tables, figure list)
  digital-twin.html   Digital Twin Task: the twin (replay, predicted, simulated) and the results of steps 1 to 4
  css/site.css        layout and styles shared by both pages, including the tabs
  css/twin.css        the twin player
  js/site.js          video player (year and view switch, side by side, speed, full screen), figure zoom
  js/twin.js          the twin: 2D map and 3D view, signal and forecast panel, scenario switch
  js/vendor/three/    three.js r128 and its OrbitControls, GLTFLoader, SkeletonUtils (MIT license), self-hosted
  config.js           where the media is served from (mediaBase)
  fonts/              Inter, Manrope, IBM Plex Mono (self-hosted, SIL Open Font License)
  vercel.json         caching and headers; with cleanUrls, /digital-twin serves digital-twin.html
  assets/             media: videos, posters, figures, report.pdf, clips.json, twin/  (see assets/README.md)
```

## Updating

- **Text or numbers:** edit `index.html`, commit, push. Vercel redeploys in about a minute.
- **New clips or figures:** run `python scripts/make_web_media.py --data-root <data folder>` (in Colab or
  locally), copy `<data folder>/web_media/*` into `website/assets/`, commit, push.
- **New twin data:** run `scripts/make_twin_data.py` (see the main README, steps 1 to 4); it writes straight into
  `website/assets/twin/`. The 3D models in `assets/twin/models/` are fixed and need no rebuild.
- **Check before pushing:** `python scripts/check_site.py` (the same check runs on GitHub for every push).
- **Preview a change without publishing:** push it to a branch and open a pull request; Vercel posts a
  preview link on the pull request. Merging the pull request publishes it.

## Local preview

```
cd website
python -m http.server 8000
```
then open http://localhost:8000 (and http://localhost:8000/digital-twin.html for the twin).
