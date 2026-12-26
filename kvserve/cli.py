"""Command-line entry points: serve, generate, download."""

from __future__ import annotations

import argparse
import sys

from kvserve.config import MODEL_ID, MODEL_REVISION, EngineConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kvserve", description="kvserve inference engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    serve = sub.add_parser("serve", help="Run the FastAPI server")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    serve.add_argument("--quantization", default="none", choices=["none", "int8", "int4"])
    serve.add_argument("--max-batch-size", type=int, default=8)
    serve.add_argument("--num-kv-blocks", type=int, default=512)

    gen = sub.add_parser("generate", help="Generate text from a prompt")
    gen.add_argument("prompt")
    gen.add_argument("--max-new-tokens", type=int, default=32)
    gen.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    gen.add_argument("--quantization", default="none", choices=["none", "int8", "int4"])
    gen.add_argument("--no-chat-template", action="store_true")

    sub.add_parser("download", help="Download the pinned model snapshot")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "download":
        from huggingface_hub import snapshot_download

        path = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
        print(path)
        return 0
    if args.cmd == "generate":
        from kvserve.engine import InferenceEngine

        cfg = EngineConfig(device=args.device, quantization=args.quantization)
        engine = InferenceEngine(cfg)
        ids = engine.encode_prompt(args.prompt, use_chat_template=not args.no_chat_template)
        out = engine.generate_ids_offline(ids, max_new_tokens=args.max_new_tokens)
        print(engine.decode_tokens(out))
        return 0
    if args.cmd == "serve":
        import uvicorn

        from kvserve.server import create_app

        cfg = EngineConfig(
            device=args.device,
            quantization=args.quantization,
            max_batch_size=args.max_batch_size,
            num_kv_blocks=args.num_kv_blocks,
        )
        uvicorn.run(create_app(cfg), host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
