"""
FL PenguinVL Video Query Node
Send a batch of frames (as video) with a text prompt to Penguin-VL.
"""

import torch

from ..fl_utils.tensor_utils import comfyui_batch_to_pil_list, sample_frames_uniformly, resize_long_side


class FL_PenguinVL_VideoQuery:
    """
    Query Penguin-VL with video frames and a text prompt.
    Treats the IMAGE batch as video frames with uniform sampling.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("FL_PENGUINVL_MODEL",),
                "images": ("IMAGE",),
                "prompt": ("STRING", {
                    "default": "Describe what happens in this video.",
                    "multiline": True,
                }),
            },
            "optional": {
                "system_prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                }),
                "max_frames": ("INT", {
                    "default": 16,
                    "min": 1,
                    "max": 128,
                    "step": 1,
                    "tooltip": "Max frames to sample from the batch. More frames = more VRAM. Model supports up to 128."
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
                    "tooltip": "Resize long side of each frame to this value. 0 = no resize."
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "query"
    CATEGORY = "FL PenguinVL"

    def query(self, model, images, prompt, system_prompt="", max_frames=16,
              max_new_tokens=512, temperature=0.7, top_p=0.9, do_sample=True,
              max_long_side=512):
        """Run video query through Penguin-VL."""
        from comfy.utils import ProgressBar
        pbar = ProgressBar(3)

        vlm = model["model"]
        processor = model["processor"]
        device = model["device"]

        # Step 1: Preprocessing (frame sampling + tokenization)
        sampled = sample_frames_uniformly(images, max_frames)
        pil_frames = comfyui_batch_to_pil_list(sampled)

        if max_long_side > 0:
            pil_frames = [resize_long_side(f, max_long_side) for f in pil_frames]

        print(f"[FL PenguinVL] Video query: {len(pil_frames)} frames sampled from {images.shape[0]} total")

        messages = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})

        messages.append({
            "role": "user",
            "content": [
                {"type": "video", "video": pil_frames, "num_frames": len(pil_frames)},
                {"type": "text", "text": prompt},
            ]
        })

        # Use conversation parameter to let the processor handle video
        # formatting, template, and image tokenization automatically
        inputs = processor(
            conversation=messages,
            return_tensors="pt",
        )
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
        input_len = inputs["input_ids"].shape[1]
        if output_ids.shape[1] > input_len:
            generated_ids = output_ids[0][input_len:]
        else:
            generated_ids = output_ids[0]
        result = processor.decode(generated_ids, skip_special_tokens=True).strip()
        pbar.update_absolute(3)

        return (result,)
