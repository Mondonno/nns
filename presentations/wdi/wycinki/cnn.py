def create_subset_model():
    return Sequential([
        Convolution2D(out_channels=CONV1_CHANNELS, kernel_size=(3, 3), seed=1),
        ActivationLayer(RectifiedLinearFunction()),
        Convolution2D(out_channels=CONV2_CHANNELS, kernel_size=(3, 3), seed=2),
        ActivationLayer(RectifiedLinearFunction()),
        MaxPooling2D(poolSize=(2, 2)),
        Flatten(),
        Dense(SUBSET_DENSE_INPUTS, 10, SoftmaxFunction(), seed=3),
    ], CrossEntropyFunction(), SubsetLearningRateFunction())
