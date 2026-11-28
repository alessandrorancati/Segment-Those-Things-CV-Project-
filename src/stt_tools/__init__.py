"""
Shared tools of the project: code used by more than one part of it (training, evaluation, notebooks).

- runner_options: the command-line options shared by the evaluation runners.

The folder that holds this package, src/, is put on sys.path by the code that uses it (see
evaluations/post_fine_tuning_evaluations/code/runners/__init__.py), so a fresh clone works without installing anything.
"""
