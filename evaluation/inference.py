"""Run blind evaluation on a single GPU, one fresh process per adapter."""

import argparse, json, sys
import torch
from transformers import (
    Qwen3_5ForConditionalGeneration,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)
from peft import PeftModel


class End(StoppingCriteria):
    def __call__(self, input_ids, scores, **kwargs):
        lines = tok.batch_decode(input_ids[:, width:], skip_special_tokens=True)
        return torch.tensor(
            ["\n" in s.lstrip() for s in lines], device=input_ids.device
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("adapter", nargs="?")
    parser.add_argument("--input", type=argparse.FileType("r"), default=sys.stdin)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    rows = sorted(map(json.loads, args.input), key=lambda z: len(z["prompt"]))
    with torch.inference_mode():
        for start in range(0, len(rows), 20):
            batch = rows[start : start + 20]
            x = tok([z["prompt"] for z in batch], padding=True, return_tensors="pt").to(
                "cuda"
            )
            width = x.input_ids.shape[1]
            y = model.generate(
                **x,
                max_new_tokens=128,
                do_sample=False,
                bad_words_ids=[tok.encode("<think>", add_special_tokens=False)],
                pad_token_id=tok.pad_token_id,
                stopping_criteria=StoppingCriteriaList([End()]),
            )
            for item, s in zip(
                batch, tok.batch_decode(y[:, width:], skip_special_tokens=True)
            ):
                print(json.dumps(dict(id=item["id"], response=s)), flush=True)
