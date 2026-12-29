=======================
Contribution Guidelines
=======================

Contributions are welcome, and they are greatly appreciated! Every little bit
helps, and credit will always be given.

You can contribute in many ways:

Types of Contributions
----------------------

Report Bugs
~~~~~~~~~~~

Report bugs via `Github Issues`_.

If you are reporting a bug, please include:

* Your version of this package, python and Numba (if you use it)
* Any other details about your local setup that might be helpful in troubleshooting, e.g. operating system.
* Detailed steps to reproduce the bug.
* Detailed description of the bug (error log etc.).


Fix Bugs
~~~~~~~~

Look through the GitHub issues for bugs. Anything tagged with "bug" is open to whoever wants to implement it.

Implement Features
~~~~~~~~~~~~~~~~~~

Look through the GitHub issues for features. Anything tagged with "help wanted"
and not assigned to anyone is open to whoever wants to implement it - please
leave a comment to say you have started working on it, and open a pull request
as soon as you have something working, so that Travis starts building it.

Issues without "help wanted" generally already have some code ready in the
background (maybe it's not yet open source), but you can still contribute to
them by saying how you'd find the fix useful, linking to known prior art, or
other such help.

Write Documentation
~~~~~~~~~~~~~~~~~~~

Probably for some features the documentation is missing or unclear. You can help with that!


Submit Feedback
~~~~~~~~~~~~~~~

The best way to send feedback is to file an issue via `Github Issues`_.

If you are proposing a feature:

* Explain in detail how it would work.
* Keep the scope as narrow as possible, to make it easier to implement. Create multiple issues if necessary.
* Remember that this is a volunteer-driven project, and that contributions  are welcome :)


Changelog, Issues and Future Work
---------------------------------

* Document notable changes in the "Unreleased" section at the top of ``CHANGELOG.rst`` as part of the pull request.
  Do not add TODOs or ideas to it.
* Concrete tasks and bugs are tracked as `Github Issues`_.
* The "Future work" section in the documentation (``docs/2_about.rst``) only lists ideas without a GitHub issue.
  Once an issue is created for an item, remove the item from the documentation.


Independent Code Review
-----------------------

Larger changes, e.g. new features, refactorings or changes to the algorithms or the public API,
need a fully independent code review done by a coding agent before they are merged:

* To avoid bias, the reviewing agent must not share any context with the implementation. Start it in a new session,
  also if a coding agent wrote the change. Do not continue or fork the session of the implementation.
* Only give it the repository, the changes and the description of the pull request or issue.
  Do not pass on the reasoning or conclusions from the implementation.
* Address the findings or explain in the pull request why they do not apply.


.. _benchmark figures:

Benchmark Figures
-----------------

The figures of the numerical error and the amount of operations in ``docs/_static/`` must be reproducible.
``scripts/numerical_stability.py`` describes how to generate them.
Update them before each release if the core code in ``multivar_horner/`` changed since the last release.
Check that the results described in ``docs/2_about.rst`` still match the figures.


Paper
-----

The paper in ``paper/`` is a published record. Do not change its content when the package,
the documentation or the benchmarks change. It must not depend on files outside of ``paper/``, since these can change:
keep separate copies of everything it includes, e.g. figures.


Releases
--------

The version of the package is stored in ``pyproject.toml`` and ``CITATION.cff``. To prepare a release:

* Rename the "Unreleased" section in ``CHANGELOG.rst`` to ``<version> (<YYYY-MM-DD>)`` and adjust its underline.
  The next notable change adds a new "Unreleased" section above it.
* Update the `benchmark figures`_ if the core code changed since the last release.
* Run ``python scripts/release.py <version> --date <YYYY-MM-DD>`` to set the version
  in ``pyproject.toml`` and the ``version`` and ``date-released`` in ``CITATION.cff``.
* Run ``python scripts/validate_release.py`` to check that all release metadata is consistent.
  This check also runs in CI and must pass before a release is published.
* Push the release branch and run the `macOS tests`_ on it. Do this before merging:
  merging the new version into ``master`` publishes it, without waiting for macOS tests.


.. _macOS tests:

Testing on macOS
----------------

The tests only run on Linux automatically. GitHub often has no macOS runner available,
so the macOS tests are a separate workflow, ``.github/workflows/macos.yml``, which has to be started manually.
Run it before every release and for changes that could behave differently on macOS,
e.g. to the compilation of the C code.

* On GitHub, open "Actions", select the "macos" workflow, click "Run workflow" and choose the branch to test.
  Alternatively use the GitHub CLI:

   .. code-block:: sh

       $ gh workflow run macos.yml --ref name-of-your-branch

* Starting the workflow requires write access to the repository. Without it, run the workflow in your fork
  (enable GitHub Actions there first), or run ``tox`` locally on a Mac.
* If the job is cancelled after about 15 minutes with the message "The job was not acquired by Runner",
  no runner was available and nothing has been tested. Use "Re-run failed jobs" to try again later.
* If the tests themselves failed, fix the problem before releasing.


Get Started!
------------

Ready to contribute? Here's how to set up this package for local development.

*  Fork this repo on GitHub.
*  Clone your fork locally

* To make changes, create a branch for local development:

   .. code-block:: sh

       $ git checkout -b name-of-your-bugfix-or-feature



* Check out the instructions and notes in ``publish.py``
* Install ``tox`` and run the tests:

   .. code-block:: sh

       $ pip install tox
       $ tox

   The ``tox.ini`` file defines a large number of test environments, for
   different Python etc., plus for checking codestyle. During
   development of a feature/fix, you'll probably want to run just one plus the
   relevant codestyle:

   .. code-block:: sh

       $ tox -e codestyle


* Commit your changes and push your branch to GitHub:

   .. code-block:: sh

       $ git add .
       $ git commit -m "Your detailed description of your changes."
       $ git push origin name-of-your-bugfix-or-feature

* Submit a pull request through the GitHub website. This will trigger the Travis CI build which runs the tests against all supported versions of Python.



.. _Github Issues: https://github.com/jannikmi/multivar_horner/issues
