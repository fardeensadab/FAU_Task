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
  figures/*.webp                  figures (see the img tags in ../index.html)
```

Build them from the Drive data folder with `python scripts/make_web_media.py --data-root <data folder>`;
it writes them to `<data folder>/web_media/`, which you copy into this folder.
