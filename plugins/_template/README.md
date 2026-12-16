# MML plugin template

You may use this template to design new MML plugins. Follow the steps to make sure maximum compatibility:

 - Create a copy of the template, rename according to the central feature the plugin offers, by convention 
   "mml_" + this single word will also be the name of your package
 - Use that name to rename ROOT/src/mml_TODO
 - Within ROOT/setup.cfg you need to replace mml_TODO three times, for the entries "name" and "version" at the very 
   beginning and once within the "entry_points" section. Sometimes the convention is to use "-" instead of "_".
 - You may provide a useful description in the ROOT/setup.cfg under "description"
 - If you want to provide new configs just place them within ROOT/src/mml_TODO/configs in the same way as you would 
   place them in the mml-core configs folder (e.g. create a folder "mode" and therein a "fancy.yaml" file to call
   a FancyScheduler you implemented in this plugin.)
 - If you provide any config files, make sure to adapt the SearchPathPlugin in ROOT/src/mml_TODO/activate.py, otherwise 
   you must remove it.
 - Place any logic to load your plugins features into MML runtime within ROOT/src/mml_TODO/activate.py, e.g. taskcreator 
   imports to create registry entries or any modification of MML components.
 - Lastly replace this README.md with a meaningful one, based on the template below.

## README template

All official plugins use the following structure. The README is shown on PyPI and included in the `mml` docs, so:

 - use absolute links (e.g. `https://github.com/IMSY-DKFZ/mml/...`), relative links break on PyPI and in the docs
 - use `bash`, `python`, `yaml` or `text` as language of code blocks
 - keep one `#` heading (the title) and use `##` and `###` below it

````markdown
# mml-TODO

One or two sentences on what the plugin adds to `mml`.

## Installation

```bash
pip install mml-TODO
```

Additional requirements and `mml.env` variables, if any.

## Usage

The new modes, configs or commands, with short examples.

## Further information

Background, references, license notes and the
[changelog](https://github.com/IMSY-DKFZ/mml/blob/main/plugins/TODO/CHANGELOG.md).
````
