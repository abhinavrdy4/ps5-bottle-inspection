"""Generate operator advice from measured findings using a local Llama 3.2 export."""

import ctypes
import re
import threading
from pathlib import Path
from time import perf_counter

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
        defect, region = finding["defect"], finding["region"]
        location = finding.get("clock") or "the marked area"
        severity = finding["severity"]
        sector = f" at {location}" if location != "center" else " near the center"
        if defect == "rim damage":
            actions = [
                f"Use angled light to inspect the glass edge{sector} for a chip.",
                f"Magnify the highlighted sealing surface{sector} and trace the break along the rim.",
                f"Have a second inspector verify the extent of the rim damage{sector} before disposition.",
            ]
        else:
            actions = [
                f"Inspect the {region}{sector} under angled light for foreign material.",
                f"Magnify the highlighted patch on the {region}{sector} to distinguish residue from glare.",
                f"Refer the bottle for a second contamination check focused on the {region}{sector}.",
            ]
        request = (
            f"An inspector holds a bottle for {severity}-severity {defect} on the {region}{sector}. "
            "Choose the most appropriate next inspection action. Answer with a single letter, A, B, or C.\n"
            + "\n".join(f"{k}. {v}" for k, v in zip("ABC", actions))
        )
        prompt = (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            + request
            + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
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
        text = "".join(parts).split("<|eot_id|>")[0].split("<|end_of_text|>")[0].strip()
        selection = re.match(
            r"^\s*\*{0,2}(?:(?i:the (?:correct )?answer is|option|answer:)\s+)?"
            r"([ABC])(?=\s*(?:[.):*\n-]|$))",
            text,
        )
        metrics["inspection_cue"] = (
            f"Hold for {severity}-severity {defect}. Reinspect the {region}{sector}."
        )
        metrics["generated_text_accepted"] = bool(selection)
        metrics["selection"] = selection.group(1).upper() if selection else None
        metrics["model_reply"] = text
        text = actions["ABC".index(metrics["selection"])] if selection else ""

        return dict(
            text=text, source="Llama 3.2 1B Instruct · ExecuTorch 1.5.1", **metrics
        )
