# Compare models in Gradflow

Open **Examples → Mini Vision Transformer**, press **Run**, then open [Experiments](http://localhost:5173/#experiments) in the top toolbar. On smaller screens the flask icon opens this page. A completed training run automatically adds a row for each captured model. If the project trains a CNN and a transformer separately, both rows use their own weights and metrics.

## Try a patch-size sweep

1. Choose **New experiment**, name it and keep the split seed at 42.
2. Select **Add setting**. Choose **Patch size** and enter `2, 4`. This named dimension changes both sides of each patch and the corresponding position grid. For the built-in 8 × 8 images the encoders receive 17 or 5 tokens respectively, including CLS.
3. Add **heads · module default** and enter `1, 2`. Add **Learning rate · optimizer adam** and enter `0.001, 0.003`.
4. Press **Run 8 experiments**. Gradflow trains copies in sequence. Invalid combinations report an error and the remaining runs continue. **Stop sweep** keeps completed runs.
5. Check up to six rows. Switch between **History**, **Architecture** and **Confusion**. Drag across a curve or point to it to inspect a value. Change the metric in the dropdown.
6. Select **Use settings** on any row to start another sweep from that configuration. To edit those blocks in Studio, open **Details & export → Edit blocks in Studio**. Export important work before replacing the current workspace.

The split seed controls dataset shuffle and split blocks and the validation split during training. Model initialization, tensor operations, augmentation and training order can introduce other variation. Compare runs with the same data, backend and stopping rules. The example uses a miniature dataset to demonstrate the architecture. **Architecture Comparison** prints held-out accuracies on 20 separate digits. In Experiments the Accuracy column is the final training accuracy. The confusion view is a diagnostic on up to the first 16 input rows for eligible classifiers, using the first output. Training time measures the interval between the initial and final epoch observations.

## Save a result

Open **Details & export** to rename a run, export its project or copy the checkpoint to **Files**. The project includes that run’s blocks, a trained `.gradflow.model.json` and an `experiment.json` summary. Click the project name in Studio and choose **Import project** to open the project. Its model file can be used with **Load model** or **Resume**. Keep external data files separately. Editing a configuration and pressing **Run** builds a fresh model.

The comparison list belongs to the current tab and clears on reload. It keeps up to 48 recent snapshots subject to a combined text budget. Export results you want to keep. A sweep accepts up to 32 combinations. Use named inputs from Files. Sweeps run without interactive prompts, image pickers or the camera. Writes made by a candidate remain private to that candidate.
