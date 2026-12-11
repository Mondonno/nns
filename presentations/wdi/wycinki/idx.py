with open(filePath, "rb") as file:
    magic, imagesCount, rowsCount, columnsCount = struct.unpack(">IIII", file.read(16))

    if magic != MNIST_IMAGES_MAGIC:
        raise ValueError(f"Incorrect IDX image magic number: expected {MNIST_IMAGES_MAGIC}, got {magic}.")
