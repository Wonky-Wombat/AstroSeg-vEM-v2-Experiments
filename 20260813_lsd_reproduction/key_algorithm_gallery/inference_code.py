def predict(
    checkpoint,
    raw_file,
    raw_dataset):

  raw = gp.ArrayKey('RAW')
  pred_lsds = gp.ArrayKey('PRED_LSDS')
  pred_affs = gp.ArrayKey('PRED_AFFS')

  scan_request = gp.BatchRequest()

  scan_request.add(raw, input_size)
  scan_request.add(pred_lsds, output_size)
  scan_request.add(pred_affs, output_size)

  context = (input_size - output_size) / 2

  source = gp.ZarrSource(
              raw_file,
          {
              raw: raw_dataset
          },
          {
              raw: gp.ArraySpec(interpolatable=True)
          })

  with gp.build(source):
    total_input_roi = source.spec[raw].roi
    total_output_roi = source.spec[raw].roi.grow(-context,-context)

  in_channels=1
  num_fmaps=12
  fmap_inc_factor=5
  ds_fact = [(2,2),(2,2)]
  num_levels = len(ds_fact) + 1
  ksd = [[(3,3), (3,3)]]*num_levels
  ksu = [[(3,3), (3,3)]]*(num_levels - 1)
  constant_upsample = True

  model = MtlsdModel(
      in_channels,
      num_fmaps,
      fmap_inc_factor,
      ds_fact,
      ksd,
      ksu,
      constant_upsample
  )

  # set model to eval mode
  model.eval()

  # add a predict node
  predict = gp.torch.Predict(
      model=model,
      checkpoint=checkpoint,
      inputs = {
                'input': raw
      },
      outputs = {
          0: pred_lsds,
          1: pred_affs})

  # this will scan in chunks equal to the input/output sizes of the respective arrays
  scan = gp.Scan(scan_request)

  pipeline = source
  pipeline += gp.Normalize(raw)

  # raw shape = h,w

  pipeline += gp.Unsqueeze([raw])

  # raw shape = c,h,w

  pipeline += gp.Stack(1)

  # raw shape = b,c,h,w

  pipeline += predict
  pipeline += scan
  pipeline += gp.Squeeze([raw])

  # raw shape = c,h,w
  # pred_lsds shape = b,c,h,w
  # pred_affs shape = b,c,h,w

  pipeline += gp.Squeeze([raw, pred_lsds, pred_affs])

  # raw shape = h,w
  # pred_lsds shape = c,h,w
  # pred_affs shape = c,h,w

  predict_request = gp.BatchRequest()

  # this lets us know to process the full image. we will scan over it until it is done
  predict_request.add(raw, total_input_roi.get_end())
  predict_request.add(pred_lsds, total_output_roi.get_end())
  predict_request.add(pred_affs, total_output_roi.get_end())

  with gp.build(pipeline):
      batch = pipeline.request_batch(predict_request)

  return batch[raw].data, batch[pred_lsds].data, batch[pred_affs].data