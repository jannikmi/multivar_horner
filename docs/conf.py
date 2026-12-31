# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.

import os
import sys
from importlib.metadata import version as package_version

# package needs to be installed (with dependencies) for auto documentation
# Get the project root dir, which is the parent dir of this

cwd = os.getcwd()
project_root = os.path.dirname(cwd)

# Insert the project root dir as the first element in the PYTHONPATH.
# This ensures that the source package is importable
sys.path.insert(0, os.path.join(project_root))

# needed for auto document, ATTENTION: must then be installed during online build!
import multivar_horner

print(multivar_horner)

# -- Project information -----------------------------------------------------

project = "multivar_horner"
copyright = "2018, Jannik Kissinger"
author = "Jannik Kissinger"

# The full version, including alpha/beta/rc tags.
release = package_version("multivar_horner")
print("release version:", release)

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",  # automatically document with docstring
    "sphinx.ext.viewcode",
    # 'sphinx.ext.pngmath', # math rendering
    # 'sphinx.ext.intersphinx', # to auto  link to other online documentations
    "sphinxcontrib.bibtex",  # https://sphinxcontrib-bibtex.readthedocs.io/en/latest
    "sphinx.ext.napoleon",  # Numpy style docstring rendering
]

bibtex_bibfiles = ["refs.bib"]

autodoc_default_options = {
    "members": "__all__",
    "member-order": "bysource",
    "special-members": "__init__",
    "undoc-members": True,
    "exclude-members": "__weakref__",
    "show-inheritance": True,
    "inherited-members": True,
}

# Napoleon settings
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = False
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = False
napoleon_use_admonition_for_references = False
napoleon_use_ivar = True
napoleon_use_param = True
napoleon_use_rtype = True

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# The suffix of source filenames.
source_suffix = ".rst"

# The master toctree document.
master_doc = "index"

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# The reST default role (used for this markup: `text`) to use for all
# documents.
# default_role = None

# If true, '()' will be appended to :func: etc. cross-reference text.
# add_function_parentheses = True

# If true, the current module name will be prepended to all description
# unit titles (such as .. function::).
# add_module_names = False

# If true, sectionauthor and moduleauthor directives will be shown in the
# output. They are ignored by default.
# show_authors = False

# A list of ignored prefixes for module index sorting.
# modindex_common_prefix = ["multivar_horner."]

# If true, keep warnings as "system message" paragraphs in the built
# documents.
# keep_warnings = False

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.

html_theme = "furo"
html_title = "multivar_horner"
html_theme_options = {
    "source_repository": "https://github.com/jannikmi/multivar_horner/",
    "source_branch": "master",
    "source_directory": "docs/",
    # the orange of the logo, darker in light mode: links must have enough contrast
    "light_css_variables": {
        "color-brand-primary": "#a8430f",
        "color-brand-content": "#a8430f",
    },
    "dark_css_variables": {
        "color-brand-primary": "#f58b53",
        "color-brand-content": "#f58b53",
    },
}

# drawn by `scripts/logo.py`
html_logo = "_static/logo.svg"
html_favicon = "_static/logo.svg"

# canonical URL: search engines should show "latest" and not the same page of another version, e.g. "stable".
# NOTE: READTHEDOCS_CANONICAL_URL contains the version which is being built
html_baseurl = "https://multivar-horner.readthedocs.io/en/latest/"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]
html_css_files = ["custom.css"]

# TODO https://github.com/adamchainz/django-mysql/blob/master/docs/conf.py
# -- Options for LaTeX output ------------------------------------------

# -- Options for manual page output ------------------------------------

# -- Options for Texinfo output ----------------------------------------
