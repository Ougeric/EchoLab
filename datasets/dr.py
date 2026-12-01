from pathlib import Path


class Dr:
    """Read GUES manifests in their original order without copying images."""

    def __init__(self, root_train):
        self.train = self._process_dir(root_train)

    @staticmethod
    def _process_dir(list_path):
        list_path = Path(list_path)
        dataset = []
        with list_path.open() as manifest:
            for index, line in enumerate(manifest):
                path, label = line.rsplit(maxsplit=1)
                dataset.append((str(list_path.parent / path), int(label), 0, 0, index))
        if not dataset:
            raise ValueError("Empty manifest: {}".format(list_path))
        return dataset
