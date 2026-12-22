"""Stage 7 default entrypoint: behavioral features with the DINOv2 encoder.

Per the repo's per-variant convention, the encoder is fixed by the filename, not a flag.
See feature_extraction.py for the engine and create_model_features_{clip,deit}.py for the
other encoders.
"""

from __future__ import annotations

import sys

import feature_extraction

if __name__ == "__main__":
    feature_extraction.main(sys.argv[1:], encoder_name="dinov2")
