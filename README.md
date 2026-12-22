# The Cat Clearly Did Not Knock Over That Mug

A single square picture (1024x1024 PNG) drawn procedurally with the Python
standard library only: a chubby orange tabby sits primly beside a freshly
tipped-over teal coffee mug, coffee pooling on the table, wearing its most
convincing deadpan innocent face.

## Run

    python3 main.py [output.png]

Default output is `/output/entry.png` (the directory is created if needed).
No third-party packages, no embedded image data: `main.py` contains its own
analytic-coverage raster canvas and a hand-rolled PNG encoder (zlib + struct).
Output is deterministic — repeated runs are byte-identical.

## License

MIT — see LICENSE.
