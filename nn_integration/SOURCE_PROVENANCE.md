# Neural-network source provenance

The integration was derived from the completed, separate project at
`D:\Documents\nn-from-scratch`. Its files were read but never edited. These
SHA-256 hashes were recorded before integration work began on July 23, 2026:

| Original file | SHA-256 |
|---|---|
| `network.py` | `902F0D8622BF147F3F6BB1927A227EF626D04F06585903A525951C292C90CEE4` |
| `train.py` | `D41226F3E84FB5C505B55A10898AF478E67FC9805CC58D233AA3102C47D79949` |
| `mnist.py` | `CEF9A4E41DC5D20CDAF2299BAEB1EF730947922446B4E2D4A3BD92826FF2B5E0` |
| `evaluation.py` | `E87A73E20191BFFBC158EEDAB1A89CABCE22933E58E750705D06BC849B96D82A` |

The copied integration keeps the architecture, initialization, activations,
loss, gradient equations, update rule, MNIST parser, and evaluation code. It
adds only:

- an injectable matmul callable in `network.py`;
- replacement of all three forward and all five backward `@` operations;
- the `ctypes` custom-CUDA backend;
- backend selection and per-epoch timing;
- the controlled NumPy-versus-CUDA training benchmark.
