import timm
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'patchcore'))
import patchcore.backbones

backbones = ["wideresnet50", "convnext_base_dinov3", "convnextv2_base_fcmae"]

for backbone_name in backbones:
    print(f"\n{'='*60}")
    print(f"Backbone: {backbone_name}")
    print(f"{'='*60}")

    model = patchcore.backbones.load(backbone_name)

    print("\nModel structure:")
    for name, module in model.named_children():
        print(f"  {name}: {type(module).__name__}")

        # Show nested layers for common structures
        if hasattr(module, '__iter__') and not isinstance(module, (str, bytes)):
            try:
                for i, submodule in enumerate(module):
                    print(f"    [{i}]: {type(submodule).__name__}")
            except:
                pass

    print("\nAll named modules (first 20):")
    for i, (name, _) in enumerate(model.named_modules()):
        if i < 20:
            print(f"  {name}")
        else:
            print("  ...")
            break
