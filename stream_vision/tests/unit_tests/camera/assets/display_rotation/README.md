Synthetic test videos: three 96x64 frames of ffmpeg's `testsrc2` pattern (H.264, no B-frames).

```sh
ffmpeg -f lavfi -i "testsrc2=size=96x64:rate=10" -frames:v 3 -pix_fmt yuv420p \
  -c:v libx264 -preset veryslow -crf 30 -bf 0 no_rotation.mp4
ffmpeg -display_rotation:v:0 -90 -i no_rotation.mp4 -c copy rotation_minus_90.mp4  # iPhone portrait
ffmpeg -display_rotation:v:0 90 -i no_rotation.mp4 -c copy rotation_90.mp4
ffmpeg -display_rotation:v:0 180 -i no_rotation.mp4 -c copy rotation_180.mp4
```
