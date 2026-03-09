"""
FL PenguinVL Image Query Node
Send a single image with a text prompt to Penguin-VL and get generated text back.
"""

import torch

from ..fl_utils.tensor_utils import comfyui_tensor_to_pil, resize_long_side


class FL_PenguinVL_ImageQuery:
    """
    Query Penguin-VL with a single image and text prompt.
    Returns generated text response.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("FL_PENGUINVL_MODEL",),
                "image": ("IMAGE",),
                "prompt": ("STRING", {
                    "default": "Describe this image in detail.",
                    "multiline": True,
                    "tooltip": "Text prompt to send with the image"
                }),
            },
            "optional": {
                "system_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "Optional system prompt to set context"
                }),
                "max_new_tokens": ("INT", {
                    "default": 512,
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
                    "tooltip": "False = greedy decoding (deterministic)"
                }),
                "max_long_side": ("INT", {
                    "default": 512,
                    "min": 0,
                    "max": 2048,
                    "step": 16,
                    "tooltip": "Resize long side of input image to this value. 0 = no resize."
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "query"
    CATEGORY = "FL PenguinVL"

    def query(self, model, image, prompt, system_prompt="", max_new_tokens=512,
              temperature=0.7, top_p=0.9, do_sample=True, max_long_side=512):
        """Run image query through Penguin-VL."""
        from comfy.utils import ProgressBar
        pbar = ProgressBar(3)

        vlm = model["model"]
        processor = model["processor"]
        device = model["device"]

        # Step 1: Preprocessing
        if image.dim() == 4:
            pil_image = comfyui_tensor_to_pil(image[0])
        else:
            pil_image = comfyui_tensor_to_pil(image)

        if max_long_side > 0:
            pil_image = resize_long_side(pil_image, max_long_side)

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

        inputs = processor(
            conversation=messages,
            return_tensors="pt",
        )
        # Move to device; cast pixel_values to model dtype to avoid float32/float16 mismatch
        inputs = {
            k: (v.to(device=device, dtype=model["dtype"]) if v.is_floating_point() else v.to(device))
            if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }
        pbar.update_absolute(1)

        # Step 2: Generation
        generate_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = top_p

        with torch.no_grad():
            output_ids = vlm.generate(**inputs, **generate_kwargs)
        pbar.update_absolute(2)

        # Step 3: Decoding
        # Some model configs return only new tokens (no input prefix)
        input_len = inputs["input_ids"].shape[1]
        if output_ids.shape[1] > input_len:
            generated_ids = output_ids[0][input_len:]
        else:
            generated_ids = output_ids[0]
        result = processor.decode(generated_ids, skip_special_tokens=True).strip()
        pbar.update_absolute(3)

        return (result,)
