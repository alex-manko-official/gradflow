# Train on a folder of images

## Prepare local files

1. Open **Files → Image datasets**. Add PNG or JPEG files to at least two classes. Alternatively, select a parent folder that contains one folder per class.
2. Select an image to check its name and dimensions, change its label or remove it. The numbers and green bars show the class distribution.
3. In **Pipeline**, select a transform and click **+ Step**. Move steps up or down. Each thumbnail shows the result so far. **Resample preview** draws another random example. The standalone preview uses 32 × 32 RGB. During a run, the loader uses the resolution specified in Blocks.
4. In **Split**, set validation and test percentages, the batch size, seed and cache limit. Each class keeps at least one training sample. Changing the seed changes the partition. With the same file order, labels, seed and settings, the loader reproduces the partition and each epoch's batch order. Weight initialization is separate.
5. Click **Save selection**. The browser remembers the pipeline and split settings locally. The original files stay in the current tab. **Clear images** removes the selection.

## Build the program

- Under the start event, set a variable such as **photos** to **Images → image loader**. Choose the image size, batch size, split percentages, seed and number of images to cache. Start with 32 × 32, a batch of 8 and two classes.
- Build a classifier with one RGB input. For example, connect **Conv2D → ReLU → GlobalAvgPool2D → Dense**. Give the last Dense layer one output per class. Compile with cross-entropy and Adam or AdamW.
- Add **Images → train … from images … epochs** and connect the model and **photos**. Choose **train** for new weights or **resume** for a fitted checkpoint with matching class names and order.
- Run the program. Files opens the image loader so you can confirm the files and pipeline. The numeric settings start from the block. **Split → Use saved split settings** applies your saved defaults. Click **Use loader** to start.

The loader reads and resizes one batch at a time. Its cache stores normalized, unaugmented samples and is capped at 8 MiB. Set the cache size to zero to decode each file on every pass. A batch must fit the tensor limit. Validation and test rows never enter the optimizer. Specify validation on the loader, and leave the model's separate validation controls unconnected.

The training chart summarizes each epoch's batch predictions after their updates, weighted by row count. The validation score uses the completed epoch's weights. The inspector keeps an unaugmented training sample for comparisons. The checkpoint stores model and optimizer state. Select the local files again after reopening the project.

## Inspect data or use a custom training loop

Use **batches in** to count batches in the train, validation or test split. Set a variable to **batch … epoch … from** and inspect **images**, **class IDs before mixing** or **class distributions**. Batch and epoch numbers begin at zero. The last batch may contain fewer samples.

MixUp blends image values and class probabilities. CutMix copies a rectangle from another image and adjusts class probabilities by the actual area copied. The image training block uses these distributions directly. For a held-out test batch use its images and class IDs with the accuracy block.

Random steps run only on training data. Channel standardization runs last on each image in every split. For segmentation, use **Images → transform on image pairs** with an image-pair dictionary. The paired transform applies one spatial map to the image and mask and marks out-of-frame pixels as ignored. Rotation uses degrees. A crop keeps the requested percentage of each side.
