# PGAN-DNN

This archive preserves my 2019 experiments with generative adversarial networks. The research question was how features learned by a discriminator could guide an image transformation network. The [training script](gan_r28_3apr_wed2019.py) shows an early experiment with MNIST.

![PGAN-DNN project cover](assets/cover.png)

## Reading the experiment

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
