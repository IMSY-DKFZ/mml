# mml-drive

This plugin provides fast data installation via a shared network drive. It extends the `create` mode to look for 
downloaded files there first. This might be useful if a team works jointly with `mml` and you want to avoid redundant 
downloading of raw datasets.

## Installation

```bash
pip install mml-drive
```

You also need to mount a network drive. On that network drive there needs to reside the following file structure: 
`MedicalMetaLearner/DOWNLOADS`. You may copy contents of your local `MML_DATA_PATH/DOWNLOADS` into that folder to 
provide the downloaded files to others. Every user that wants to use the drive needs to add the following line to 
their `mml.env` file:

```bash
export MML_NW_DRIVE=path/to/drive/root
```

Without `MML_NW_DRIVE`, `mml create` downloads datasets as usual.

## Usage

Just use `mml create` as usual. If the network drive offers a dataset, `mml` copies it from there instead of 
downloading it.

## Further information

See the [changelog](https://github.com/IMSY-DKFZ/mml/blob/main/plugins/drive/CHANGELOG.md).
