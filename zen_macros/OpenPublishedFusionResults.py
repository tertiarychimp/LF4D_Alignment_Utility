"""Open the published fusion CZI and any published review CZIs in ZEN."""
import json

with open(LF4D_TILE_MANIFEST, "r", encoding="utf-8") as request:
    paths = json.load(request)

for path in paths:
    image = Zen.Application.LoadImage(path, False)
    if image is None:
        raise RuntimeError("ZEN could not open " + path)
    Zen.Application.Documents.Add(image)
    print("Opened: " + path)
