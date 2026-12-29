# Train Mini U-Net on local images

Use **Images → paired images and masks** to bring your own segmentation data into a program. File selection opens in Studio during the run.

1. Prepare PNG or JPEG images and one grayscale PNG mask for each image. Match the names, for example `lake.jpg` with `lake.png` or `lake_mask.png`. Both files in a pair need the same original dimensions.
2. Open **Examples → Mini U-Net**. Above the assignments to `samples` and `targets`, set a new variable `pairs` to **paired grayscale images and binary masks**. Set width and height to 8 to match the example network.
3. Replace the sample generator in `samples` with **images of image pairs** connected to `pairs`. Replace the generator in `targets` with **masks of image pairs** connected to the same variable. This makes one file selection supply both tensors.
4. Click **Run**, select your images and masks separately, then choose **Use pairs**. Open **Visuals** to compare inputs, expected labels, predictions and errors.

Both files use the same nearest-neighbor sampling grid. Studio matches names case-insensitively and preserves the order of the images. The `names` entry in the pairs dictionary lists the filenames in this order.

## Choosing the mask format

- **Binary** treats black as class 0 and every nonzero gray level as class 1. This works with 0/1 and 0/255 masks.
- **Class ID** reads the 8-bit grayscale byte as the class number. For three classes, save values 0, 1 and 2, then set the final convolution to three filters. A white pixel represents class 255 in this mode.
- Fully transparent mask pixels become −1 and are excluded from classification loss and accuracy. Use opaque pixels for other labels. Convert color-coded or semitransparent masks to grayscale IDs first.

Images become normalized tensors of shape `[batch, height, width, channels]`. Masks have shape `[batch, height, width]`. For RGB, use three input channels and adjust the network input shape. The example uses one grayscale channel.

The picker reads files locally. Each original can have up to 16,777,216 pixels. Each resized image can have up to 65,536 values. Training also needs room for class scores at every pixel. Reduce the image size or number of pairs if Studio reports a tensor size limit.

Studio can include generated tensors and dictionary entries in project snapshots. Review **Files** before sharing an exported project.
