"""Shared inspection prompts and validation of model-selected actions."""

import re


def prepare_advice(finding):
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
    cue = f"Hold for {severity}-severity {defect}. Reinspect the {region}{sector}."
    return prompt, actions, cue


def finish_advice(reply, actions, cue, metrics):
    text = reply.split("<|eot_id|>")[0].split("<|end_of_text|>")[0].strip()
    selection = re.match(
        r"^\s*\*{0,2}(?:(?i:the (?:correct )?answer is|option|answer:)\s+)?"
        r"([ABC])(?=\s*(?:[.):*\n-]|$))",
        text,
    )
    metrics["inspection_cue"] = cue
    metrics["generated_text_accepted"] = bool(selection)
    metrics["selection"] = selection.group(1).upper() if selection else None
    metrics["model_reply"] = text
    text = actions["ABC".index(metrics["selection"])] if selection else ""

    return dict(
        text=text, source="Llama 3.2 1B Instruct · ExecuTorch 1.5.1", **metrics
    )
