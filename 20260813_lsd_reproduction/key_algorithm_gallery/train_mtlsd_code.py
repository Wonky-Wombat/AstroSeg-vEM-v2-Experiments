# lets just view the mean offset y channels
# train for ~1k iterations, view every 100th batch
# show the prediction as well as the ground truth

lsd_channels = {'offset (y)': 0}
aff_channels = {'affs': 0}

train(
    iterations=1001,
    show_every=100,
    show_pred=True,
    lsd_channels=lsd_channels,
    aff_channels=aff_channels)