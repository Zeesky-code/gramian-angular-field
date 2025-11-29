# Implementation of a multi-channel Gramian Angular Field (GAF) image matrix using Sine/Cosine encoding

This repository provides a TensorFlow implementation of Gramian Angular Fields (GAF) for time-series data.
It includes:

- Conversion of multi-feature time series into GASF (Gramian Angular Summation Field)

- Conversion into GADF (Gramian Angular Difference Field)

- Output format: [B, T, T, 2F] images

- Visualization tools (Matplotlib)


This code is useful for research involving:

- Time-series classification

- Medical data

- Deep learning models requiring 2D image inputs

- Exploratory data analysis


## What is a Gramian Angular Field?

A GAF converts a 1D time series into a 2D image by:

1. Normalizing values into [-1, 1]
2. Converting each value into polar coordinates via: 𝜙=arccos(𝑥)
3. Computing outer products across time steps:

𝐺𝐴𝑆𝐹(𝑖,𝑗) = cos(𝜙𝑖+𝜙𝑗)

𝐺𝐴𝐷𝐹(𝑖,𝑗) = sin(𝜙𝑖−𝜙𝑗)
GADF(i,j)=sin(ϕ

Both matrices preserve temporal relations and allow CNNs to process time-series patterns as images.


### Installation
pip install tensorflow matplotlib numpy

### Usage Example

Inside main.py, an example demonstrates how to:

- Prepare a batch of time-series data

- Convert to GAF

- Save the visualization as an image (Codespaces-friendly)