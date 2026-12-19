import pytest
import torch
from PIL import Image

from src import dataset


def left_red_right_blue(width, height):
    # Red / green / blue vertical thirds
    image = Image.new("RGB", (width, height), (0, 255, 0))
    image.paste((255, 0, 0), (0, 0, width // 3, height))
    image.paste((0, 0, 255), (2 * width // 3, 0, width, height))
    return image


@pytest.mark.parametrize("encoder, size", [("efficientnet", 384), ("clip", 224)])
def test_pretrained_transform_crops_the_centre_instead_of_squashing(encoder, size):
    # In a 3:1 image the centre square is exactly the green third
    out = dataset.get_encoder_transforms(encoder)[1](left_red_right_blue(900, 300))
    assert out.shape == (3, size, size)
    centre_column = out[:, size // 2, size // 8: -size // 8]
    assert torch.allclose(centre_column, centre_column[:, :1].expand_as(centre_column), atol=1e-4)


def test_vit_training_transform_augments_but_eval_transform_does_not():
    train_tf, eval_tf = dataset.get_encoder_transforms("vit")
    image = left_red_right_blue(224, 224)
    assert torch.equal(eval_tf(image), eval_tf(image))
    assert not torch.equal(train_tf(image), train_tf(image))


def test_encoder_transforms_reject_unknown_encoder():
    with pytest.raises(ValueError, match="resnet"):
        dataset.get_encoder_transforms("resnet")


def test_image_dataset_gives_each_image_once_with_its_name(tmp_path):
    for name in ["a.jpg", "b.jpg"]:
        Image.new("RGB", (224, 224)).save(tmp_path / name)
    data = dataset.ImageDataset(["a.jpg", "b.jpg"], tmp_path, dataset.get_encoder_transforms("vit")[1])
    assert len(data) == 2
    assert data[1][0].shape == (3, 224, 224)
    assert [data[i][1] for i in range(2)] == ["a.jpg", "b.jpg"]
