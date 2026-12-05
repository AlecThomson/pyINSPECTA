# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
# import os
# import sys
# sys.path.insert(0, os.path.abspath('.'))
from __future__ import annotations

from pathlib import Path

import nbconvert
import nbformat


def setup(app):
    """Write the demo notebook as RST, with its figures, before Sphinx reads it."""
    examples = Path(app.confdir) / "examples"
    notebook = nbformat.read(examples / "demo.ipynb", as_version=4)
    rst, resources = nbconvert.RSTExporter().from_notebook_node(notebook)
    (examples / "demo.rst").write_text(rst)
    for name, data in resources["outputs"].items():
        (examples / name).write_bytes(data)


# -- Project information -----------------------------------------------------

project = "sdhdf"
copyright = "2023, CSIRO"
author = "Lawrence Toomey, George Hobbs, Alec Thomson"

# The full version, including alpha/beta/rc tags
release = "0.1.0"


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
    "sphinx_rtd_theme",
    "myst_parser",
    "sphinx_autodoc_typehints",
    "autoapi.extension",
    "nbsphinx",
    "sphinxarg.ext",
]

autoapi_type = "python"
autoapi_dirs = ["../sdhdf"]
autoapi_member_order = "groupwise"
autoapi_keep_files = False
autoapi_root = "autoapi"
autoapi_add_toctree_entry = True


# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", '_build', '**.ipynb_checkpoints', 'outputs']


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "furo"
html_static_path = ["_static"]
html_css_files = [
    "css/custom.css",
]


# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
