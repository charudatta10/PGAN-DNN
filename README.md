# PGAN-DNN

This archive preserves my 2019 experiments with generative adversarial networks. The research question was how features learned by a discriminator could guide an image transformation network. The [training script](gan_r28_3apr_wed2019.py) shows an early experiment with MNIST.

![PGAN-DNN project cover](assets/cover.png)

## Run the Python 3 baseline

With uv installed, use Python 3.11 and the CPU wheels in requirements.txt.

```sh
uv venv --python 3.11
uv pip install -r requirements.txt
uv run --no-project python train.py --smoke --steps 2
uv run --no-project python train.py --steps 10 --batch 32
```

The first command after setup tests both optimizers with synthetic images. The second downloads MNIST into data/ and writes samples.png. The generator maps 64 noise values to a 28 × 28 grayscale image. Real and generated images share the same dimensions and range. A short run checks execution only.

### Run the convolutional port

```sh
uv run --no-project python train.py --conv --batch 2 --steps 2 --output conv.png
```

The [PyTorch port](models.py) follows the original six-stage encoder, skip connections and patch discriminator. It resizes MNIST to 64 × 64 and repeats the grayscale channel three times. Noise and images now have compatible shapes. Each discriminator patch gets a target, and both optimizers share the same generator and discriminator. Batch normalization in the bottleneck needs at least two examples per batch.

The default compact model is a separate baseline. Both runs use binary adversarial loss as in the archived training loop. Neither is a reproduction of published perceptual-loss benchmarks.

## Reading the historical experiment

| Start here | What to look for |
| --- | --- |
| `DCGAN1` | How the generator and discriminator are assembled in Keras |
| `MNIST_DCGAN1` | How the input images are loaded and reshaped |
| `train` | Alternating updates to the discriminator and adversarial model |
| `plot_images` | How the script saves generated samples |

## Reproduction notes

The original environment used Python 2, NumPy, TensorFlow, standalone Keras and Matplotlib. Exact versions were not recorded. The script imports the legacy `tensorflow.examples.tutorials.mnist` loader, so a current TensorFlow installation will not run it unchanged.

The historical entry point is `python gan_r28_3apr_wed2019.py`. The main block requests ten training steps with a batch size of 25. Before attempting a port, check the tensor shapes. The loader produces 28 × 28 grayscale images, while the training loop samples 64 × 64 × 3 noise arrays. Trace the generated image shape through the discriminator before combining real and generated batches.

## Research context

Image de-raining and inpainting motivated the broader work on perceptual losses. The included MNIST script does not establish results on either task. For my later work on efficient image generation, see [selected publications](https://charudatta10.github.io/portfolio/#publications).

## License

All rights reserved.
