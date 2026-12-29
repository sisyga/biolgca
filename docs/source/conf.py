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
import importlib.metadata
import os
# import sys
# sys.path.insert(0, os.path.abspath('.'))

#import pathlib
import sys

from docutils.parsers.rst import Directive

sys.path.insert(0, os.path.abspath('../..'))
sys.path.insert(0, os.path.abspath('..'))  # docs/lite.py
#sys.path.insert(0, pathlib.Path(__file__).parents[2].resolve().as_posix())


# -- Project information -----------------------------------------------------

project = 'biolgca'
copyright = '2018–2026, Technische Universität Dresden'
author = 'Simon Syga'

# The full version, from the installed package (uv sync installs it, also on Read the Docs)
release = importlib.metadata.version('biolgca')
version = '.'.join(release.split('.')[:2])


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
	'sphinx.ext.duration',  # measure duration of sphinx processing
	'sphinx.ext.doctest',  # include test snippets
	'sphinx.ext.autodoc',
	'sphinx.ext.autosummary',
	'numpydoc',
	'sphinx_autodoc_typehints',
	'myst_nb',
	'lite',  # docs/lite.py: the notebooks in the browser, with a button on their pages
	#'sphinx.ext.napoleon'  # enable numpydoc-style docstring parsing
	#'myst_parser'
	#'m2r2'
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'alabaster'
# standard: 'alabaster'
# matplotlib: 'sphinxdoc'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static/']
html_style = 'css/methods.css'

#def setup(app):
#    app.add_css_file("css/custom.css")

# generate autosummary even if no references
# configured like https://github.com/JamesALeedham/Sphinx-Autosummary-Recursion/
autosummary_generate = True  # Turn on sphinx.ext.autosummary
autosummary_imported_members = False  # Do not include imported members
# Classes and decorators differ only in case; Windows needs distinct filenames for their API pages.
autosummary_filename_map = {
    "lgca.rules.interaction": "lgca.rules.interaction-function",
    "lgca.rules.stack": "lgca.rules.stack-function",
}
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False

#autoclass_content = "both"  # Add __init__ doc (ie. params) to class summaries
html_show_sourcelink = False  # Remove 'view source code' from top of page (for html, not python)
autodoc_inherit_docstrings = True  # If no docstring, inherit from base class
set_type_checking_flag = True  # Enable 'expensive' imports for sphinx_autodoc_typehints
add_module_names = False # Remove namespaces from class/method signatures

# change root document
root_doc = 'index'

# Execute the tutorials (seconds each) from a clean kernel during every docs
# build; the zoo and example notebooks run for minutes and are rendered with the
# outputs saved by docs/execute_notebooks.py (BIOLGCA_DOCS_EXECUTE_ALL=1, as
# docs/build.py --execute-all sets it, executes them too). Cell exceptions are
# documentation build failures. CI executes every notebook.
nb_execution_mode = "force"
nb_execution_excludepatterns = ([] if os.environ.get("BIOLGCA_DOCS_EXECUTE_ALL")
                                else ["zoo/*.ipynb", "examples/*.ipynb"])
nb_execution_timeout = 600
nb_execution_raise_on_error = True

# formatting
add_function_parentheses = True  # default True
add_module_names = True  # default True
# To Do: html_theme_options = ...  see https://www.sphinx-doc.org/en/master/usage/theming.html#builtin-themes
# To Do: other HTML config https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# alabaster customization
# https://alabaster.readthedocs.io/en/latest/customization.html#theme-options
# to do: github button and read the rest
html_theme_options = {
    'fixed_sidebar' : True,
    'extra_nav_links': {  # below the contents, on every page
        'Studio online (3.0 preview)': 'https://sisyga.github.io/biolgca/',
        'Source code on GitHub': 'https://github.com/sisyga/biolgca',
    },
}
html_logo = '../images/biolgca_v2.png'


class LegacyNamesTable(Directive):
    """The interaction names of get_lgca and the models that accept them, read from the package."""

    def run(self):
        from docutils import nodes
        from docutils.statemachine import StringList

        from lgca.legacy_names import legacy_names_table

        table = legacy_names_table()
        columns = list(next(iter(table.values())))
        lines = [".. list-table::", "   :header-rows: 1", "", "   * - Name"]
        lines += [f"     - {column}" for column in columns]
        for name, accepted in table.items():
            lines.append(f"   * - ``{name}``")
            lines += [f"     - {'✓' if accepted[column] else ''}" for column in columns]
        container = nodes.container()
        self.state.nested_parse(StringList(lines, source="legacy-names-table"), self.content_offset, container)
        return container.children


def setup(app):
    # Matplotlib docstrings inherited by lgca classes (e.g. LatticeAnimation)
    # use Matplotlib's :rc: role for rcParams; render it as literal text.
    from docutils import nodes
    from docutils.parsers.rst import roles

    roles.register_generic_role("rc", nodes.literal)
    app.add_directive("legacy-names-table", LegacyNamesTable)
