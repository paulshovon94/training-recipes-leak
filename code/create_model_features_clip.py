"""Stage 7 variant entrypoint: behavioral features with the CLIP image encoder.

Behavioral blocks (v1/v2/v3/v6) use CLIP image embeddings; v5 alignment is CLIP regardless,
so it matches the DINOv2/DeiT variants. See feature_extraction.py for the engine.
"""

from __future__ import annotations

import sys

import feature_extraction

if __name__ == "__main__":
    feature_extraction.main(sys.argv[1:], encoder_name="clip")
