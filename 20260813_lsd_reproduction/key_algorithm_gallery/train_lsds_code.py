# train for ~1k iterations, view every 100th batch
# lets just view the mean offset y channel
# show the prediction as well as the ground truth
# will take longer to converge than affs

channels = {'offset (y)': 0}

train(iterations=1001, batch_size=3, show_every=100, show_pred=True, channels=channels)