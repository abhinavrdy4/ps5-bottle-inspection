"""Generate operator advice from measured findings using a local Llama 3.2 export."""

import ctypes
import threading
from pathlib import Path
from time import perf_counter

from advice_text import finish_advice, prepare_advice

import torch
from executorch.extension.llm import runner as runner_module
from executorch.extension.llm.runner import GenerationConfig, TextLLMRunner


class Advisor:
    def __init__(self, directory):
        directory = Path(directory)
        for file in ("llama.pte", "tokenizer.json"):
            if not (directory / file).is_file():
                raise FileNotFoundError(
                    f"Missing {directory / file}. Run python fetch_model.py first."
                )
        # Register CPU kernels before loading the delegated PTE.
        native = Path(runner_module.__file__).resolve().parents[3] / "lib"
        self.libraries = [
            ctypes.CDLL(
                str(native / f"libexecutorch_{name}.so"), mode=ctypes.RTLD_GLOBAL
            )
            for name in (
                "threadpool",
                "kernels_optimized",
                "kernels_quantized",
                "backend_xnnpack",
            )
        ]
        torch.ops.load_library(
            str(native.parent / "extension/llm/custom_ops/libcustom_ops_aot_lib.so")
        )
        torch.set_num_threads(4)
        self.runner = TextLLMRunner(
            str(directory / "llama.pte"), str(directory / "tokenizer.json")
        )
        self.config = GenerationConfig(echo=False, max_new_tokens=12, temperature=0)
        self.lock = threading.Lock()

    def advise(self, finding):
        prompt, actions, cue = prepare_advice(finding)
        parts, metrics = [], {}

        def stats(s):
            metrics["tokens"] = s.num_generated_tokens
            metrics["first_token_ms"] = s.first_token_ms - s.inference_start_ms
            elapsed = s.inference_end_ms - s.first_token_ms
            metrics["decode_tokens_s"] = (
                round(1000 * max(0, s.num_generated_tokens - 1) / elapsed, 2)
                if elapsed > 0
                else None
            )

        with self.lock:
            start = perf_counter()
            self.runner.reset()
            self.runner.generate(prompt, self.config, parts.append, stats)
            metrics["response_ms"] = round((perf_counter() - start) * 1000, 1)
        return finish_advice("".join(parts), actions, cue, metrics)
