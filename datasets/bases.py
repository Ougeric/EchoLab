from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True


def read_image(img_path):
    with Image.open(img_path) as image:
        return image.convert("RGB")


class ImageDataset(Dataset):
    """Apply the same transform independently to each image in a paired sample."""

    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img_path, pid, camid, trackid, idx = self.dataset[index]
        if isinstance(img_path, tuple):
            images = []
            for path in img_path:
                image = read_image(path)
                images.append(self.transform(image) if self.transform else image)
            return tuple(images) + pid + (camid, trackid) + img_path + idx
        image = read_image(img_path)
        if self.transform:
            image = self.transform(image)
        return image, pid, camid, trackid, img_path, idx
