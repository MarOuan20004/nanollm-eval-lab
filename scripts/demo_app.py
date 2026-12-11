#!/usr/bin/env python3
"""Local interactive Playground HTTP server for trained NanoDecoderLM checkpoints."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nanollm.model import NanoDecoderLM, NanoLLMConfig  # noqa: E402
from scripts.benchmark_kv_cache import compute_kv_cache_bytes  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("demo_app")

DEFAULT_CHECKPOINT = REPO_ROOT / "artifacts" / "nano_tinystories" / "checkpoint.pt"
DEFAULT_TOKENIZER = REPO_ROOT / "artifacts" / "nano_tinystories" / "tokenizer.json"
DEFAULT_HTML = REPO_ROOT / "demo" / "index.html"


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")))


def load_benchmark_metadata(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Load real training, KV-cache, and ablation reports from benchmarks/results."""
    results_dir = repo_root / "benchmarks" / "results"
    return {
        "training": _read_json_if_exists(results_dir / "nano_training_latest.json"),
        "kv_bench": _read_json_if_exists(results_dir / "kv_cache_bench_latest.json"),
        "ablation": _read_json_if_exists(results_dir / "ablation_latest.json"),
    }


class NanoPlaygroundEngine:
    """Thread-safe inference engine wrapping a trained NanoDecoderLM checkpoint."""

    def __init__(
        self,
        model: NanoDecoderLM | None = None,
        tokenizer: Any | None = None,
        cfg: NanoLLMConfig | None = None,
        device: torch.device | None = None,
        repo_root: Path = REPO_ROOT,
    ) -> None:
        self.repo_root = repo_root
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self._lock = threading.Lock()
        self.metadata = load_benchmark_metadata(repo_root)

        if self.model is not None:
            self.model.to(self.device)
            self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        tokenizer_path: Path = DEFAULT_TOKENIZER,
        repo_root: Path = REPO_ROOT,
    ) -> NanoPlaygroundEngine:
        """Load trained checkpoint & tokenizer from disk; degrade cleanly if absent."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not checkpoint_path.is_file() or not tokenizer_path.is_file():
            logger.warning(
                "Checkpoint or tokenizer missing (%s, %s); serving benchmark preview mode.",
                checkpoint_path,
                tokenizer_path,
            )
            return cls(model=None, tokenizer=None, cfg=None, device=device, repo_root=repo_root)

        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        cfg = NanoLLMConfig(**ckpt["config"])
        model = NanoDecoderLM(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        logger.info(
            "Loaded NanoDecoderLM (%d params) on %s.",
            model.count_parameters(),
            device.type,
        )
        return cls(model=model, tokenizer=tokenizer, cfg=cfg, device=device, repo_root=repo_root)

    @property
    def checkpoint_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None and self.cfg is not None

    def meta(self) -> dict[str, Any]:
        """Return model metadata and benchmark reports for GET /api/meta."""
        model_cfg: dict[str, Any] | None = None
        if self.model is not None and self.cfg is not None:
            model_cfg = {
                "vocab_size": self.cfg.vocab_size,
                "d_model": self.cfg.d_model,
                "n_heads": self.cfg.n_heads,
                "n_layers": self.cfg.n_layers,
                "max_seq_len": self.cfg.max_seq_len,
                "pos_encoding": self.cfg.pos_encoding,
                "norm_type": self.cfg.norm_type,
                "mlp_type": self.cfg.mlp_type,
                "parameters": self.model.count_parameters(),
            }
        return {
            "checkpoint_loaded": self.checkpoint_loaded,
            "device": self.device.type,
            "model_config": model_cfg,
            **self.metadata,
        }

    def _run_once(
        self,
        prompt_tensor: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        seed: int,
        use_kv_cache: bool,
    ) -> tuple[list[int], float]:
        assert self.model is not None
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        out_tensor = self.model.generate(
            prompt_tensor,
            max_new_tokens=max_new_tokens,
            use_kv_cache=use_kv_cache,
            temperature=temperature,
            top_k=top_k,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        prompt_len = prompt_tensor.shape[1]
        gen_ids = [int(x) for x in out_tensor[0, prompt_len:].tolist()]
        return gen_ids, elapsed_ms

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 30,
        seed: int = 42,
        use_kv_cache: bool = True,
        compare_kv_cache: bool = False,
    ) -> dict[str, Any]:
        """Generate continuation and telemetry from the loaded NanoDecoderLM."""
        if (
            not self.checkpoint_loaded
            or self.model is None
            or self.tokenizer is None
            or self.cfg is None
        ):
            raise RuntimeError(
                "No trained NanoDecoderLM checkpoint is loaded. Run `make train` first."
            )

        clean_prompt = prompt.strip() or "Once upon a time,"
        clamped_tokens = max(1, min(int(max_new_tokens), 200))
        clamped_temp = max(0.0, min(float(temperature), 2.0))
        clamped_top_k = max(0, min(int(top_k), 100))
        resolved_top_k = clamped_top_k if clamped_top_k > 0 else None
        seed_val = int(seed)

        encoded = self.tokenizer.encode(clean_prompt)
        prompt_ids: list[int] = [int(x) for x in encoded.ids]
        if not prompt_ids:
            prompt_ids = [0]
        # Ensure total sequence fits within model context window
        max_prompt = max(1, self.cfg.max_seq_len - clamped_tokens)
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]

        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        with self._lock, torch.inference_mode():
            if compare_kv_cache:
                gen_ids_kv, kv_ms = self._run_once(
                    prompt_tensor,
                    clamped_tokens,
                    clamped_temp,
                    resolved_top_k,
                    seed_val,
                    use_kv_cache=True,
                )
                gen_ids_no, no_ms = self._run_once(
                    prompt_tensor,
                    clamped_tokens,
                    clamped_temp,
                    resolved_top_k,
                    seed_val,
                    use_kv_cache=False,
                )
                gen_ids = gen_ids_kv if use_kv_cache else gen_ids_no
                elapsed_ms = kv_ms if use_kv_cache else no_ms
                exact_match = gen_ids_kv == gen_ids_no
                live_speedup = round(no_ms / max(kv_ms, 1e-6), 2)
            else:
                gen_ids, elapsed_ms = self._run_once(
                    prompt_tensor,
                    clamped_tokens,
                    clamped_temp,
                    resolved_top_k,
                    seed_val,
                    use_kv_cache=bool(use_kv_cache),
                )
                kv_ms = elapsed_ms if use_kv_cache else 0.0
                no_ms = elapsed_ms if not use_kv_cache else 0.0
                exact_match = True
                live_speedup = 1.0

        prompt_decoded = str(self.tokenizer.decode(prompt_ids, skip_special_tokens=True))
        completion_text = str(self.tokenizer.decode(gen_ids, skip_special_tokens=True))
        full_text = str(self.tokenizer.decode(prompt_ids + gen_ids, skip_special_tokens=True))
        token_strings = [
            str(self.tokenizer.decode([tid], skip_special_tokens=False)) for tid in gen_ids
        ]

        total_len = len(prompt_ids) + len(gen_ids)
        kv_footprint_kb = round(
            compute_kv_cache_bytes(self.cfg, seq_len=total_len, batch_size=1) / 1024.0, 2
        )
        tok_per_sec = round(len(gen_ids) / max(elapsed_ms / 1000.0, 1e-6), 1)

        result: dict[str, Any] = {
            "prompt": prompt_decoded,
            "completion": completion_text,
            "full_text": full_text,
            "tokens": token_strings,
            "prompt_token_count": len(prompt_ids),
            "generated_token_count": len(gen_ids),
            "elapsed_ms": round(elapsed_ms, 2),
            "tok_per_sec": tok_per_sec,
            "kv_cache_footprint_kb": kv_footprint_kb,
            "use_kv_cache": bool(use_kv_cache),
            "temperature": round(clamped_temp, 2),
            "top_k": clamped_top_k,
            "seed": seed_val,
            "compare_kv_cache": bool(compare_kv_cache),
        }
        if compare_kv_cache:
            result["kv_cache_ms"] = round(kv_ms, 2)
            result["no_cache_ms"] = round(no_ms, 2)
            result["live_speedup"] = live_speedup
            result["exact_match"] = exact_match
        return result


class PlaygroundRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving demo/index.html, /api/meta, and /api/generate."""

    def __init__(
        self,
        *args: Any,
        engine: NanoPlaygroundEngine,
        html_path: Path,
        **kwargs: Any,
    ) -> None:
        self.engine = engine
        self.html_path = html_path
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        route = self.path.split("?", 1)[0]
        if route in ("/", "/index.html"):
            if not self.html_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "demo/index.html not found"})
                return
            html_bytes = self.html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)
            return

        if route == "/api/meta":
            self._send_json(HTTPStatus.OK, self.engine.meta())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})

    def do_POST(self) -> None:
        route = self.path.split("?", 1)[0]
        if route != "/api/generate":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw_body.decode("utf-8"))
            if not isinstance(req, dict):
                raise ValueError("Request body must be a JSON object.")
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
            return

        try:
            out = self.engine.generate(
                prompt=str(req.get("prompt", "Once upon a time, a little")),
                max_new_tokens=int(req.get("max_new_tokens", 80)),
                temperature=float(req.get("temperature", 0.8)),
                top_k=int(req.get("top_k", 30)),
                seed=int(req.get("seed", 42)),
                use_kv_cache=bool(req.get("use_kv_cache", True)),
                compare_kv_cache=bool(req.get("compare_kv_cache", False)),
            )
            self._send_json(HTTPStatus.OK, out)
        except RuntimeError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch local NanoDecoderLM Playground UI.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    args = parser.parse_args()

    engine = NanoPlaygroundEngine.from_checkpoint(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
    )
    handler_cls = partial(PlaygroundRequestHandler, engine=engine, html_path=args.html)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    logger.info("Serving NanoLLM-Eval-Lab Playground at http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down Playground server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
