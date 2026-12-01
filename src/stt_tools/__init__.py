"""
Shared tools of the project: code used by more than one part of it (training, evaluation, notebooks).

- options: command-line options as data (`Option`) and `make_parser`, which builds a parser from a list of them;
- runner_options: the options shared by the evaluation runners, ready to put in a runner's list;
- dataset_loaders: the loaders of the evaluation datasets;
- image_loop: the loop of the evaluation runners over the images, with all the models inside it (each image loaded
  and prepared once for all of them);
- cache: what is reused instead of recomputed, and the keys that say when (the key of the runners' records,
  `Replay` for the validation steps of the training).

The folder that holds this package, src/, is put on sys.path by the code that uses it (training/__init__.py and, in
evaluations/post_fine_tuning_evaluations/code/, runners/__init__.py and utilities/__init__.py), so a fresh clone works
without installing anything.
"""
