"""
FL PenguinVL Model Loader Node
Downloads and loads Penguin-VL model from HuggingFace.
"""

from comfy.utils import ProgressBar

from ..fl_utils.model_manager import load_model


class FL_PenguinVL_LoadModel:
    """
    Load Penguin-VL vision-language model.
    Downloads model from HuggingFace on first use to ComfyUI/models/penguin_vl/.
    Supports 2B and 8B variants with optional 4-bit quantization.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_variant": (["2B", "8B"], {
                    "default": "2B",
                    "tooltip": "Model size. 2B needs ~6GB VRAM (fp16), 8B needs ~18GB VRAM (fp16)"
                }),
                "precision": (["auto", "fp32", "fp16", "bf16"], {
                    "default": "auto",
                    "tooltip": "auto = fp16 on CUDA, fp32 on CPU"
                }),
                "device": (["auto", "cuda", "cpu"], {
                    "default": "auto",
                    "tooltip": "auto selects CUDA if available"
                }),
            },
            "optional": {
                "use_4bit": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Use 4-bit quantization to reduce VRAM (requires bitsandbytes)"
                }),
                "force_reload": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Force re-download and reload of the model"
                }),
            }
        }

    RETURN_TYPES = ("FL_PENGUINVL_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "FL PenguinVL"

    def load_model(self, model_variant: str, precision: str, device: str,
                   use_4bit: bool = False, force_reload: bool = False):
        """Load the Penguin-VL model and processor."""
        pbar = ProgressBar(3)

        def progress_callback(current, total):
            pbar.update_absolute(current)

        model_info = load_model(
            variant=model_variant,
            precision=precision,
            device_str=device,
            use_4bit=use_4bit,
            force_reload=force_reload,
            progress_callback=progress_callback,
        )
        return (model_info,)
