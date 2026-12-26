# Nested

A 66-second, seamlessly looping film in which every world turns out to be a detail of a larger one.

A blue landscape is the scales of a butterfly's wing. The butterfly rests on a flower in a meadow. The meadow lines the shore of a rainbow hot spring. The spring blinks. It is the eye of an animal the size of a mountain range, gliding over an ocean of cloud. That sky hangs inside a dewdrop, the dewdrop is one of thousands on a spider's web, each holding its own world, and the web is the large-scale structure of a universe, whose light is the glint on the scales of a butterfly's wing.

Nothing is downloaded: no models, textures, footage, samples or generated images. Every shape, material and sound comes from the Python in `film/`.

| World | How it is made |
|---|---|
| Wing, butterfly, flower | Half a million individually placed scales, blue from a view-angle-dependent structural-colour material; path-traced |
| Meadow, hot spring | Procedural grass, coneflowers and trees; bacterial colour bands follow the depth of the basin |
| The eye and the animal | Signed-distance sculpture turned into a mesh; the shell is a mountain range cut by simulated rainfall, and its waterfalls start where those rivers reach the rim |
| Cloud ocean | Volumetric ray marcher with multiple-scattering approximation (`clouds.py`) |
| Dewdrop, web | Refracted views of the finished shots, one per drop |
| Cosmic web | A gravitational N-body simulation of 16.7 million particles (`cosmos_sim.py`) |
| Score, sound | Synthesised in NumPy (`score.py`), circular in time so the loop has no seam |

## Rendering

`farm/job.json` describes a render. Pushing a change to it starts `.github/workflows/render.yml`, which splits the film over 20 GitHub runners in two passes (the dewdrops need the finished footage of the world inside them), then conforms, encodes and attaches the film to a release.

Locally, after `farm/setup.sh`:

    blender -b -P film/render.py -- --shot W --frames 330 --res 1920x1080 --spp 24 --out exr
    python3 film/comp.py out exr/W_00330.exr

`film/timeline.py` is the edit: which rendered frames make up each frame of the film.
