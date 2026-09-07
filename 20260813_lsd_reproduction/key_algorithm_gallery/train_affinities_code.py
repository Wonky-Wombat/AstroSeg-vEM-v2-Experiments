# number of input feature maps to the network (will also be number of output feature maps)
num_fmaps = 12

ds_fact = [(2,2),(2,2)]
num_levels = len(ds_fact) + 1
ksd = [[(3,3), (3,3)]]*num_levels
ksu = [[(3,3), (3,3)]]*(num_levels - 1)

# create unet
unet = UNet(
    in_channels=1,
    num_fmaps=num_fmaps,
    fmap_inc_factor=5,
    downsample_factors=ds_fact,
    kernel_size_down=ksd,
    kernel_size_up=ksu,
    constant_upsample=True)

# add an extra convolution to get from 12 feature maps to 2 (affs in x,y)
model = torch.nn.Sequential(
    unet,
    ConvPass(num_fmaps, 2, [[1, 1]], activation='Sigmoid'))

# set loss and optimizer
loss = WeightedMSELoss()
optimizer = torch.optim.Adam(lr=0.5e-4, params=model.parameters())