# Space Skybox Generator

![Example](images/space_cross.png)

A simple procedural skybox generator for OpenGL cubemap skyboxes.

The script was created because I could not find any available skybox of endless black space with stars. It generates such a skybox procedurally. It was used in [this](https://github.com/admtrv/SchwarzschildBlackHole) project.

# Output format

The generator produces one PNG image in a 4x3 horizontal cross cubemap layout:

```
[    ][ +Y ][    ][    ]
[ -X ][ +Z ][ +X ][ -Z ]
[    ][ -Y ][    ][    ]
```

These skybox images usually have the following pattern:

![Layout](images/cross_layout.png)

# Requirements

```bash
pip install pillow numpy
```

# Usage

Example:

```bash
python generate_space.py --face-size 1024 --stars 18000 --dust 6000 --haze 600
```

This creates a `4096x3072` PNG image.
