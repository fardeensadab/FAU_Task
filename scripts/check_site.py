"""Checks the static website before it is deployed (run by GitHub Actions, or locally).

    python scripts/check_site.py

Fails when the HTML references a page file (CSS, JS, fonts) that does not exist, when a file is too
large for comfortable hosting, or when an image has no alt text. Missing media in website/assets/ is
reported as a warning (an error with --strict), so the code can be pushed before the media.
"""
import os
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "website"
MAX_MB = 25          # per file; GitHub warns above 50 MB, Vercel serves anything but large files cost bandwidth
errors, warnings = [], []


class Refs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs, self.imgs_without_alt = [], 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        for key in ("src", "href", "poster"):
            v = a.get(key)
            if v and not re.match(r"^(https?:|mailto:|#|data:)", v):
                self.refs.append(v.split("#")[0].split("?")[0])
        if tag == "img" and not a.get("alt"):
            self.imgs_without_alt += 1


PAGES = ("index.html", "digital-twin.html")


def twin_refs():
    """Files the digital twin page loads from js/twin.js: the data listed in assets/twin/meta.json and the 3D models."""
    import json
    meta = SITE / "assets" / "twin" / "meta.json"
    refs = ["assets/twin/meta.json"]
    if not meta.exists():
        return refs
    m = json.loads(meta.read_text(encoding="utf-8"))
    for name, y in m.get("years", {}).items():
        refs += [f"assets/twin/tracks_{name}.json", f"assets/twin/plate_{name}.jpg"]
        refs += [f"assets/twin/{f}" for f in (y.get("plates") or {}).values()]
        if y.get("forecast"):
            refs.append(f"assets/twin/{y['forecast']}")
        if (y.get("height") or {}).get("file"):
            refs.append(f"assets/twin/{y['height']['file']}")
        if y.get("video") is not False:
            refs += [f"assets/twin/twin_{name}.mp4", f"assets/twin/twin_{name}_clear.mp4"]
    js = (SITE / "js" / "twin.js").read_text(encoding="utf-8")
    for key in re.findall(r'file: "([a-z-]+)"', js) + ["bicycle", "traffic-light"]:
        refs.append(f"assets/twin/models/{key}.glb")
    people = re.search(r"const PEOPLE = \[([^\]]+)\]", js)
    for n in re.findall(r'"([a-z-]+)"', people.group(1)) if people else []:
        refs.append(f"assets/twin/models/person-{n}.glb")
    for f in ("three.min.js", "OrbitControls.js", "GLTFLoader.js", "SkeletonUtils.js"):
        refs.append(f"js/vendor/three/{f}")
    return refs


def main():
    p = Refs()
    for page in PAGES:
        p.feed((SITE / page).read_text(encoding="utf-8"))
    p.refs += twin_refs()
    cfg = (SITE / "config.js").read_text(encoding="utf-8")
    m = re.search(r'mediaBase:\s*"([^"]*)"', cfg)
    media_local = (m.group(1) if m else "assets/") == "assets/"
    # the videos the player switches between are built in js/site.js
    for y in ("2019", "2025"):
        for name in ("boxes_blur", "speed", "boxes_clear", "speed_clear"):
            p.refs += [f"assets/videos/{name}_{y}.mp4", f"assets/videos/{name}_{y}.jpg"]
    for ref in sorted(set(p.refs)):
        path = SITE / ref
        if ref.startswith("assets/") and not media_local:
            continue  # served from the external media host
        if not path.exists():
            (errors if not ref.startswith("assets/") else warnings).append(f"missing: {ref}")
    if p.imgs_without_alt:
        errors.append(f"{p.imgs_without_alt} <img> without alt text")
    for f in SITE.rglob("*"):
        if f.is_file() and f.stat().st_size > MAX_MB * 1e6:
            errors.append(f"too large ({f.stat().st_size / 1e6:.1f} MB > {MAX_MB} MB): {f.relative_to(SITE)}")
    gh = bool(os.environ.get("GITHUB_ACTIONS"))
    for w in warnings:
        print(("::warning::" if gh else "warning: ") + w)
    for e in errors:
        print(("::error::" if gh else "error: ") + e)
    strict = "--strict" in sys.argv
    if errors or (strict and warnings):
        sys.exit(1)
    print(f"ok: {len(set(p.refs))} local references checked")


if __name__ == "__main__":
    main()
