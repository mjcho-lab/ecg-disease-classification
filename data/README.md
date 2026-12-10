# PTB-XL data

From the repository root, run `python scripts/download_data.py` and then
`python -m src.data.ptbxl`. The downloader streams the official PTB-XL 1.0.3 ZIP
(1,839,504,686 bytes), verifies the ZIP CRC and release SHA-256 for every
extracted waveform and metadata file listed in the release checksum manifest
and extracts the 100 Hz records. Allow roughly 4 GB of local disk space for
the archive, extracted recordings, and cache. Use `--archive /path/to/file.zip`
with an existing official ZIP. The observed official ZIP SHA-256 was
`2d98687a9c69c8df03dbd69e0c569b3363981a0f667861c279c747d4aec29812`.

The preprocessor writes separate memory-mapped arrays and aligned metadata
under `data/cache/ptb-xl-100hz/`. Use a fresh output directory to rebuild.
Source metadata and cache fingerprints are recorded in
[experiment.json](../results/metrics/experiment.json).

PTB-XL is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The source is Wagner et al. (2022), [PTB-XL v1.0.3 on PhysioNet](https://doi.org/10.13026/kfzx-aw45).
Cite the original dataset article as well. [Wagner et al., 2020](https://doi.org/10.1038/s41597-020-0495-6).

Repository code uses the MIT license. The ECG example figure is a rendered
visualization of PTB-XL training waveforms, attributed to the PTB-XL authors
under CC BY 4.0. Source files, patient identifiers, per-record predictions,
and preprocessing cache files are gitignored.
