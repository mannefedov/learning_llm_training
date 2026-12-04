"""Prepare the disk token cache selected by an MLX training config."""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def main():
    parser = argparse.ArgumentParser(description="Stream and tokenize a corpus to disk")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env", override=False)
    from llm_training.pretraining.token_cache import prepare_cache

    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    from llm_training.tokenization.pretrained import ensure_tokenizer
    ensure_tokenizer(config["tokenizer"])
    accumulation = config["training"].get("gradient_accumulation_steps", 1)
    if not isinstance(accumulation, int) or isinstance(accumulation, bool) or accumulation < 1:
        raise ValueError("gradient_accumulation_steps must be a positive integer")
    token_limit = (config["training"]["steps"] * config["training"]["batch_size"] * accumulation
                   * config["model"]["context_length"] + 1)
    cache = config["cache"]
    if "train_tokens" in cache:
        token_limit = cache["train_tokens"]
        if type(token_limit) is not int or token_limit < 2:
            raise ValueError("cache.train_tokens must be an integer >= 2")
    after_cache = Path(cache["after"]) if "after" in cache else None
    prepare_cache(Path(config["cache"]["directory"]), config["data"],
                  Path(config["tokenizer"]["path"]), config["tokenizer"]["eos_token"], token_limit,
                  allow_short_train=after_cache is None and config["training"].get("sampling", "random") == "sequential",
                  after_cache=after_cache)
    print(f"Cache ready: {config['cache']['directory']}", flush=True)


if __name__ == "__main__":
    main()
    # Only the standalone CLI takes this path, after successful preparation
    # and closed output files. Arrow 26 can deadlock in its native destructors
    # even after Python cleanup: https://github.com/apache/arrow/issues/45214
    # Avoid those destructors; never mask a preparation exception with success.
    # os._exit also skips multiprocessing's atexit cleanup. Run that cleanup
    # explicitly so named semaphore finalizers execute before the tracker exits.
    from multiprocessing.util import _exit_function
    _exit_function()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
