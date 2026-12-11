# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Synaptics Incorporated.

"""Download intfloat/multilingual-e5-small and convert it to the numpy files textcmd.py loads."""
import argparse
import logging
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "tools"))

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_FILES = ("config.json", "tokenizer.json", "model.safetensors")
OUT_FILES = ("config.json", "vocab.json", "weights.npz", "word_emb.npy")
log = logging.getLogger("homey_control_api.setup")


def default_out():
    from app_utils.paths import MODELS_DIR
    return Path(MODELS_DIR) / "multilingual-e5-small-numpy"


def download_and_export(out, force=False):
    out = Path(out)
    if not force and all((out / f).is_file() for f in OUT_FILES):
        log.info("Model already converted in %s", out)
        return
    from huggingface_hub import hf_hub_download
    import export_model
    with tempfile.TemporaryDirectory() as tmp:
        for f in MODEL_FILES:
            log.info("Downloading %s/%s", MODEL_ID, f)
            hf_hub_download(MODEL_ID, f, local_dir=tmp)
        log.info("Converting to numpy files in %s", out)
        export_model.main(tmp, str(out))
    log.info("Done. homey_api.py finds the model there by default (config key text_model).")


if __name__ == "__main__":
    from app_utils.demo_utils import run_demo_setup_cli
    from app_utils.log import add_logging_args, configure_logging

    parser = argparse.ArgumentParser(description="Download and convert the text-command model.")
    parser.add_argument("--out", default=None, help="output folder (default: models/multilingual-e5-small-numpy)")
    parser.add_argument("--force", action="store_true", help="download and convert again")
    add_logging_args(parser)
    args = parser.parse_args()
    configure_logging(args.logging, args.log_file)
    run_demo_setup_cli(lambda: download_and_export(args.out or default_out(), args.force),
                       HERE / "requirements.txt", log, demo_name="homey_control_api")
