# Ecto Studio as a full video package

What Studio covers, end to end, and where each part runs.

| Step | In Studio | Engine |
|---|---|---|
| Get models | Settings > Models: Ecto's list or any Hugging Face link, onto this computer, your server or Kaggle | `POST /v1/ecto/models/pull` |
| Text to video | Create | generation |
| Image to video | Create > Start picture: the picture becomes the first frame | `image` (uploaded with `POST /v1/video/inputs`, or sent through the Kaggle relay) |
| Long clips (up to 60 s) | Create > Length, with one prompt per part | `long`, `chunk_prompts` |
| Variations | Create > 4 takes | one job per seed |
| Edit | Colours, light, camera, remove, add, any area (any shape, several at once), longer, trim and speed | edits |
| Sound | Create > Sound, or Finish > Add sound | `audio: mmaudio` (weights CC-BY-NC: non-commercial) |
| Smoother motion | Create > Smoother motion (made with the clip), or Finish > Smoother (motion-compensated, any clip) | `interpolate` |
| Finish and export | Under each clip: Smoother, Crisper, Add sound, WebM, GIF | `post_video`, `export_format` (ffmpeg, no model) |
| Story | Story tab: clips in order, each cut, fade or straight cut, joined into one video | `stitch_videos`, `stitch_cuts`, `transition` (ffmpeg, no model) |
| Library | Search, filter, play, save, copy as command | |

Finish and Story steps take seconds and need no GPU; each makes a new clip in the Library. On Kaggle, Studio sends
its own copy of each clip along, so they still work after the notebook restarts.

Self-review: the order is generate, edit, finish, join, export, which is the order people work in. Audio across
joined clips is dropped (clips rarely all have sound, and mixed streams break the join); add sound to the joined
video with Finish > Add sound instead. GIFs are capped at 640 px and 15 fps to stay small.
