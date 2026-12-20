"""Fine-tune official InstanSeg brightfield weights on diatom cell instances."""

from importlib.metadata import version

import cv2
import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .protocol import GRID, normalize, run
else:
    from protocol import GRID, normalize, run


class InstanSegBaseline:
    """Adapt the official brightfield nucleus head to the whole-cell target."""

    name = "instanseg"
    side = 192
    batch = 4
    snapshots = (300, 850, 1600, 2400)
    grid = (
        {"seed_threshold": 0.70, "mask_threshold": 0.53, "peak_distance": 5},
        {"seed_threshold": 0.60, "mask_threshold": 0.53, "peak_distance": 5},
        {"seed_threshold": 0.78, "mask_threshold": 0.53, "peak_distance": 5},
        {"seed_threshold": 0.70, "mask_threshold": 0.50, "peak_distance": 5},
        {"seed_threshold": 0.70, "mask_threshold": 0.58, "peak_distance": 5},
        {"seed_threshold": 0.70, "mask_threshold": 0.53, "peak_distance": 9},
        {"seed_threshold": 0.60, "mask_threshold": 0.53, "peak_distance": 9},
    )

    def __init__(self, weights):
        self.weights = weights
        self.spec = {
            "upstream": f"instanseg-torch {version('instanseg-torch')}",
            "initial_model": "brightfield_nuclei v0.1.1",
            "optimizer": "AdamW",
            "forward_dtype": "bfloat16 during fitting, float32 during inference",
            "learning_rate": 0.0002,
            "weight_decay": 0.0001,
            "target": "whole cell using the single brightfield head",
            "loss": "official Lovasz hinge and L1 seed distance",
            "patch_target_window": 96,
            "decoder_window": 112,
            "input_scale": 0.25,
            "normalization_percentiles": [0.1, 99.9],
            "resize_labels": "nearest-exact",
            "pretrained_batchnorm_stats": "updated while fine-tuning",
        }

    def initialize(self):
        from instanseg.utils.loss.instanseg_loss import InstanSeg, ProbabilityNet
        from instanseg.utils.models.InstanSeg_UNet import InstanSeg_UNet

        pretrained = torch.jit.load(str(self.weights), map_location="cpu")
        if pretrained.cells_and_nuclei or [
            pretrained.dim_coords,
            pretrained.n_sigma,
            pretrained.dim_seeds,
        ] != [2, 2, 1]:
            raise ValueError("Expected the official single-target brightfield export")

        # Restore the trainable architecture and both pretrained weight sets.
        network = InstanSeg_UNet(in_channels=3, out_channels=[2, 2, 1])
        network.pixel_classifier = ProbabilityNet(embedding_dim=4, width=5)
        network.load_state_dict(pretrained.fcn.state_dict(), strict=True)
        network.pixel_classifier.load_state_dict(
            pretrained.pixel_classifier.state_dict(), strict=True
        )
        probe = torch.linspace(0, 1, 3 * 32 * 32).reshape(1, 3, 32, 32)
        with torch.no_grad():
            torch.testing.assert_close(network.eval()(probe), pretrained.fcn(probe))
        self.model = network.to(device="cuda:0", memory_format=torch.channels_last)
        self.method = InstanSeg(
            n_sigma=2,
            dim_coords=2,
            dim_seeds=1,
            window_size=96,
            device="cuda:0",
            seed_loss_fn="l1_distance",
            binary_loss_fn_str="lovasz_hinge",
        )
        self.method.pixel_classifier = self.model.pixel_classifier
        return self.model

    def optimizer(self):
        return torch.optim.AdamW(
            self.model.parameters(), lr=0.0002, weight_decay=0.0001
        )

    def prepare(self, rgb):
        return cv2.resize(
            normalize(rgb, 0.1),
            (GRID[1] // 4, GRID[0] // 4),
            interpolation=cv2.INTER_AREA,
        )

    def training_loss(self, images, masks):
        x = torch.from_numpy(images).to("cuda:0").clamp(-2, 3)
        y = torch.from_numpy(masks.astype(np.int32)).to("cuda:0")[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model(x.contiguous(memory_format=torch.channels_last))
        return self.method(logits.float(), y)

    def dense(self, image):
        x = torch.from_numpy(image.transpose(2, 0, 1)).to("cuda:0")[None].clamp(-2, 3)
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % 16, 0, -h % 16), mode="reflect")
        return self.model(x)[0, :, :h, :w].float()

    def decode(self, field, params):
        masks = self.method.postprocessing(
            field,
            **params,
            window_size=112,
            overlap_threshold=0.3,
            min_size=15,
            cleanup_fragments=True,
            max_seeds=4000,
        )[0]
        return cv2.resize(
            masks.cpu().numpy().astype(np.uint16),
            GRID[::-1],
            interpolation=cv2.INTER_NEAREST_EXACT,
        )


if __name__ == "__main__":
    run(InstanSegBaseline)
