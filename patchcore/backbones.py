import timm  # noqa
import torchvision.models as models  # noqa

_BACKBONES = {
    "wideresnet50": 'timm.create_model("wide_resnet50_2.racm_in1k", checkpoint_path="pretrain_weight/wide_resnet50_2.racm_in1k.safetensors")',
    "convnext_base_dinov3": 'timm.create_model("convnext_base.dinov3_lvd1689m", checkpoint_path="pretrain_weight/convnext_base.dinov3_lvd1689m.safetensors")',
    "convnextv2_base_fcmae": 'timm.create_model("convnextv2_base.fcmae_ft_in22k_in1k", checkpoint_path="pretrain_weight/convnextv2_base.fcmae_ft_in22k_in1k.safetensors")',
}


def load(name):
    return eval(_BACKBONES[name])
