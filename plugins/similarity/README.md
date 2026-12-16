# mml-similarity

This plugin provides the `similarity` mode to compute task similarities (or distances) between any two tasks. It 
supports a bunch of similarity measures:

 * `fed` - Fisher Embedding Distance
 * `mmd` - Maximum Mean Discrepancy
 * `kld` - Kullback Leibler Divergence
 * `emd` - Earth Mover's Distance
 * `fid` - Frechet Inception Distance
 * `ens` - Ensemble Distance (combine any other distances to compute this)
 * `semantic` - semantic distance (default)

## Installation

```bash
pip install mml-similarity
```

## Usage

The new mode `similarity` computes task distances, the measure is selected via the `distance` config. For example to 
compute the Fisher Embedding Distance call

```bash
mml similarity distance=fed task_list=[...]
```

Task distances can be leveraged by other plugins - e.g. `mml-suggest`.

## Further information

See the [changelog](https://github.com/IMSY-DKFZ/mml/blob/main/plugins/similarity/CHANGELOG.md).
