"""Stage 7 variant entrypoint: behavioral features with the DeiT encoder.

See feature_extraction.py for the engine.
"""

from __future__ import annotations

import sys

import feature_extraction

if __name__ == "__main__":
    feature_extraction.main(sys.argv[1:], encoder_name="deit")
