# Website media

The site expects these files here (or at the address set in `../config.js`):

```
assets/
  report.pdf                      the report
  clips.json                      which 30 s each clip covers (written by the script)
  videos/boxes_blur_2019.mp4 .jpg detection boxes + blurred pedestrians, 2019
  videos/boxes_blur_2025.mp4 .jpg same, 2025
  videos/speed_2019.mp4 .jpg      live speed + trails, 2019
  videos/speed_2025.mp4 .jpg      same, 2025
  videos/boxes_clear_2019.mp4 .jpg the same clips without blur (blur switch in the player)
  videos/boxes_clear_2025.mp4 .jpg
  videos/speed_clear_2019.mp4 .jpg
  videos/speed_clear_2025.mp4 .jpg
  videos/prediction_2019.mp4 .jpg near-miss prediction, 2019
  figures/*.webp                  figures (see the img tags in ../index.html and ../digital-twin.html)
  twin/meta.json                  digital twin: scale, zones, signal, near-misses, scenarios
  twin/tracks_<name>.json         tracks, 5 positions per second (2019, 2025, 2025full, sim, sim_*)
  twin/plate_<name>[_<period>].jpg  empty-street images (day, dusk, evening for the 30-minute video)
  twin/forecast_2025full.json     per-second state and forecasts for the predicted twin
  twin/height_<name>.png          height map for the 3D relief (Depth Anything V2)
  twin/twin_<year>[_clear].mp4    the 7-minute clips played next to the replay twin
  twin/models/*.glb               3D models: Rgsdev vehicles and Kenney people and traffic light (CC0),
                                  bicycle by Clint Bellanger (CC-BY 3.0)
```

The twin's files are written by `python scripts/make_twin_data.py --data-root <data folder>` (straight into
`twin/`); the twin figures (`figures/twin_*.webp`) by `scripts/make_web_media.py` like the others.

Build them from the Drive data folder with `python scripts/make_web_media.py --data-root <data folder>`;
it writes them to `<data folder>/web_media/`, which you copy into this folder.
