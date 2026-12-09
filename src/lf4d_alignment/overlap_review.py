"""Stream independent registered sources into a calibrated review CZI."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np


@contextmanager
def review_writer(path: Path, scene_ids, spacing, origin, dtype, compression):
    from pylibCZIrw import czi

    names = {index: f"ZEN scene {scene + 1}" for index, scene in enumerate(scene_ids)}
    display = {
        index: czi.ChannelDisplaySettingsDataClass(
            True, czi.TintingMode.Color,
            czi.Rgb8Color(*((0, 255, 0) if index % 2 else (255, 0, 0))),
            0.0, 1.0,
        )
        for index in names
    }
    with czi.create_czi(str(path), exist_ok=False, compression_options=compression) as writer:
        def write(start, shape, sources):
            for index in names:
                if index in sources:
                    pixels, valid, *_ = sources[index]
                    planes = np.where(valid, pixels, 0)
                    if np.issubdtype(dtype, np.integer):
                        limits = np.iinfo(dtype)
                        planes = np.clip(np.rint(planes), limits.min, limits.max)
                    planes = planes.astype(dtype, copy=False)
                else:
                    planes = np.zeros(shape, dtype=dtype)
                for z, plane in enumerate(planes, start):
                    writer.write(plane, plane={"C": index, "Z": z})

        yield write
        writer.write_metadata(
            document_name="LF4D unfused registration-channel review",
            channel_names=names, display_settings=display,
            **{f"scale_{axis}": pitch * 1e-6 for axis, pitch in zip("xyz", spacing)},
            custom_attributes={f"LF4DOrigin{axis}Um": value for axis, value in zip("XYZ", origin)},
        )
