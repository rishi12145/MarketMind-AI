"""One-time, explicit download of public CPU model artifacts. No API keys."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import model_info, snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(".models"))
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()
    models = {
        "MARKET_EMBEDDING_MODEL": "sentence-transformers/all-MiniLM-L6-v2",
        "MARKET_SENTIMENT_MODEL": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    }
    if not args.skip_llm:
        models["MARKET_PLANNER_MODEL"] = "Qwen/Qwen2.5-0.5B-Instruct"
    manifest = {}
    for var, repo in models.items():
        info = model_info(repo, token=False)
        target = args.output / repo.split("/")[-1] / info.sha
        snapshot_download(
            repo_id=repo,
            revision=info.sha,
            local_dir=target,
            token=False,
            allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model", "*.py", "tokenizer*", "vocab*", "merges*", "README.md"],
            ignore_patterns=["onnx/*", "openvino/*", "rust_model*"],
        )
        manifest[var] = {"repo": repo, "revision": info.sha, "path": str(target.resolve())}
        print(f"$env:{var} = '{target.resolve()}'", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
