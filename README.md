# Clipping Versus Rounding in Power of Two Block Scales

A toy MXFP4-style quantizer on synthetic blocks that sweeps where the block max lands on the 4-bit grid, showing how clipping error and rounding error trade off for different block distributions, with and without a block Hadamard rotation.

Inspired by Frumkin et al., MXFP4 for LLM Inference: Complementary Post-Training Quantization Techniques and Their Interactions (arXiv:2611.32873). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/mxfp4-block-scale-clipping-2873/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Best theta, Gaussian blocks | 7.2 |
| Best theta, Laplace blocks | 7.3 |
| Best theta, Student-t (3 dof) blocks | 7.3 |
| Best theta, Student-t after Hadamard rotation | 7.2 |
| Values per block | 32 |
| Floor rule minus best error, Gaussian (dB) | 0.323 |
| Floor rule minus best error, Laplace (dB) | 0.225 |
| Floor rule minus best error, Student-t (dB) | 0.165 |
| Floor rule minus best error, rotated Student-t (dB) | 0.244 |
| Number of synthetic blocks | 4096 |
| Error drop from rotation, Student-t (dB) | 2.118 |
| Clipping share of Student-t error at best theta | 0.0776 |

- In this toy run on 4096 synthetic blocks of 32 values, the lowest error for every variant came at a theta of 7.2 or 7.3. That is a little below the value near 8 that matches the common floor-based exponent rule.
- The best theta in the sweep had lower error than the floor rule in every variant. The gap was 0.323 dB for Gaussian blocks, 0.225 dB for Laplace, 0.165 dB for Student-t with 3 degrees of freedom, and 0.244 dB for the rotated Student-t blocks.
- Setting theta to 6, so that nothing ever clips, was slightly worse than the floor rule here. For the Student-t blocks the error was -16.29 dB at theta 6 against -16.90 dB with the floor rule.
- Applying a 32-point Hadamard rotation to the Student-t blocks lowered the best error by 2.118 dB, from -17.06 dB to -19.18 dB.
- At its best theta, clipping made up a share of 0.0776 of the Student-t error. Rounding made up the rest.

## Limits

- This is a toy illustration on synthetic data that the script generates. It does not use any real model weights or activations, and it is not the paper's data.
- It is a single small run with one setup (block size 32, 4096 blocks). No repeated seeds and no error bars were reported, so small gaps like 0.165 dB may not be stable.
- It only illustrates the idea of trading clipping against rounding. It is not a test of the paper's method and it is not compared with any published result.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
