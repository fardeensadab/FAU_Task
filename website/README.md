# Project website

A static site (plain HTML, CSS and JavaScript, no build step) that presents the results, figures and
video clips. Hosted on Vercel; deployed automatically from GitHub.

```
website/
  index.html        all page content (text, tables, figure list)
  css/site.css      layout and styles
  js/site.js        video player (year and view switch, side by side, speed, full screen), figure zoom
  config.js         where the media is served from (mediaBase)
  fonts/            Inter, Manrope, IBM Plex Mono (self-hosted, SIL Open Font License)
  vercel.json       caching and headers
  assets/           media: videos, posters, figures, report.pdf, clips.json  (see assets/README.md)
```

## Updating

- **Text or numbers:** edit `index.html`, commit, push. Vercel redeploys in about a minute.
- **New clips or figures:** run `python scripts/make_web_media.py --data-root <data folder>` (in Colab or
  locally), copy `<data folder>/web_media/*` into `website/assets/`, commit, push.
- **Check before pushing:** `python scripts/check_site.py` (the same check runs on GitHub for every push).
- **Preview a change without publishing:** push it to a branch and open a pull request; Vercel posts a
  preview link on the pull request. Merging the pull request publishes it.

## Local preview

```
cd website
python -m http.server 8000
```
then open http://localhost:8000.
