"""
FL PenguinVL Batch Image Query Node
Process each image in a batch independently with the same prompt.
"""

import torch

from ..fl_utils.tensor_utils import comfyui_tensor_to_pil, resize_long_side


class FL_PenguinVL_BatchImageQuery:
    """
    Query Penguin-VL with each image in a batch independently.
    Returns concatenated text results separated by a configurable separator.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("FL_PENGUINVL_MODEL",),
                "images": ("IMAGE",),
                "prompt": ("STRING", {
                    "default": "Describe this image.",
                    "multiline": True,
                }),
            },
            "optional": {
                "system_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                }),
                "max_new_tokens": ("INT", {
                    "default": 256,
                    "min": 1,
                    "max": 4096,
                    "step": 1,
                }),
                "temperature": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                }),
                "top_p": ("FLOAT", {
                    "default": 0.9,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                }),
                "do_sample": ("BOOLEAN", {
                    "default": True,
                }),
                "separator": ("STRING", {
                    "default": "\n---\n",
                    "multiline": False,
                    "tooltip": "Separator between results for each image"
                }),
                "max_long_side": ("INT", {
                    "default": 512,
                    "min": 0,
                    "max": 2048,
                    "step": 16,
                    "tooltip": "Resize long side of each image to this value. 0 = no resize."
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "query_batch"
    CATEGORY = "FL PenguinVL"

    def query_batch(self, model, images, prompt, system_prompt="", max_new_tokens=256,
                    temperature=0.7, top_p=0.9, do_sample=True, separator="\n---\n",
                    max_long_side=512):
        """Run image query on each image in the batch independently."""
        from comfy.utils import ProgressBar

        vlm = model["model"]
        processor = model["processor"]
        device = model["device"]

        batch_size = images.shape[0]
        pbar = ProgressBar(batch_size)
        results = []

        print(f"[FL PenguinVL] Batch query: processing {batch_size} images")

        for i in range(batch_size):
            pil_image = comfyui_tensor_to_pil(images[i])

            if max_long_side > 0:
                pil_image = resize_long_side(pil_image, max_long_side)

            # Build conversation
            messages = []
            if system_prompt and system_prompt.strip():
                messages.append({"role": "system", "content": system_prompt.strip()})

            messages.append({
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt},
                ]
            })

            # Process and generate
            inputs = processor(
                conversation=messages,
                return_tensors="pt",
            )
            inputs = {
                k: (v.to(device=device, dtype=model["dtype"]) if v.is_floating_point() else v.to(device))
                if isinstance(v, torch.Tensor) else v
                for k, v in inputs.items()
            }

            generate_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
            }
            if do_sample:
                generate_kwargs["temperature"] = temperature
                generate_kwargs["top_p"] = top_p

            with torch.no_grad():
                output_ids = vlm.generate(**inputs, **generate_kwargs)

            input_len = inputs["input_ids"].shape[1]
            if output_ids.shape[1] > input_len:
                generated_ids = output_ids[0][input_len:]
            else:
                generated_ids = output_ids[0]
            result = processor.decode(generated_ids, skip_special_tokens=True).strip()
            results.append(result)

            pbar.update(1)

        return (separator.join(results),)
