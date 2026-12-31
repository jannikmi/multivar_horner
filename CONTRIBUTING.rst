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

Look through the GitHub issues for bugs. Every issue which is not assigned to anyone is open to whoever
wants to fix it. `Claim the issue`_ before you start.

Implement Features
~~~~~~~~~~~~~~~~~~

Look through the GitHub issues for features. Every issue which is not assigned to anyone is open to whoever
wants to implement it. Issues labelled "help wanted" are ready to be implemented, see `Issue Labels`_.
Issues labelled "open question" are not: clarify the question in the issue first, see `Open Questions`_.
`Claim the issue`_ before you start.

You can also contribute to an issue by saying how you'd find the feature useful, linking to known prior art, or
other such help.

Write Documentation
~~~~~~~~~~~~~~~~~~~

Probably for some features the documentation is missing or unclear. You can help with that!

Keep the ``README.md`` brief. Do not repeat details from the documentation (``docs/``) in it,
e.g. benchmark tables, numbers or examples. Summarise them in one or two sentences and link to the documentation instead.
Visualisations, e.g. a banner, a diagram or a figure of a benchmark, are welcome if they help to understand the package quickly.
Use absolute URLs for images, since PyPI does not resolve relative paths, and add an alternative text.


Submit Feedback
~~~~~~~~~~~~~~~

The best way to send feedback is to file an issue via `Github Issues`_.

If you are proposing a feature:

* Explain in detail how it would work.
* Keep the scope as narrow as possible, to make it easier to implement. Create multiple issues if necessary.
* Remember that this is a volunteer-driven project, and that contributions  are welcome :)


Claim the Issue
---------------

Everyone is free to work on every issue which nobody else is working on, independent of its labels.
Claiming an issue avoids duplicated work. This applies to everyone, including the maintainer and coding agents:

* Check that nobody is working on the issue already: it is not assigned, and there is no comment or open pull request
  which says so. Otherwise coordinate with them in the issue first.
* Before changing any code, assign the issue to yourself, or leave a comment if you do not have the permission.
  Coding agents assign it to the person they are working for.
* Open a draft pull request which links the issue as soon as you have something working,
  so that the tests run in GitHub Actions.
* If you stop working on the issue, remove the assignment or say so in a comment.


Issue Labels
------------

The label "help wanted" is a promise: a pull request which meets the criteria of the issue will be merged.
Maintainers only add it if all of the following apply, and remove it as soon as one of them does not any more:

* The benefit is established. It is not an open question whether the change is worth it.
* The approach and changes to the public API are decided.
* The issue states how to verify the result, with numbers for changes to the performance or the accuracy.
* The change fits into a single pull request which can be reviewed easily.
* Nobody is working on it, and a maintainer has the time to review it.

End the description of these issues with the following line, since everyone who works on an issue reads it,
including coding agents: "Before you start, read ``AGENTS.md`` and ``CONTRIBUTING.rst``, and claim this issue."

It is fine if no issue has this label.

Other labels:

* "open question": not ready to be implemented, see `Open Questions`_.
* "blocked": cannot be started until something else is finished. The issue states what it is waiting for.
* "maintenance": tooling, packaging, compatibility or benchmarks. The behaviour of the package does not change.
* "enhancement" and "bug": changes to the package itself.


Open Questions
--------------

The label "open question" marks issues which are not ready to be implemented: even a correct and complete
pull request could be rejected, because it is unclear whether the change is worth it or how it should work.
An issue never has both this label and "help wanted". Do not start with a complete implementation:

* If the issue asks whether somebody needs the change, describe your use case in a comment.
* If the benefit or the approach is unclear, first post the measurements of a small prototype
  as a comment in the issue, not as a pull request.
* Continue once a maintainer has confirmed in the issue that the change is wanted.
  The maintainer then removes the label.
* A negative result answers the question as well and is a valuable contribution.


Get Started!
------------

Ready to contribute? Here's how to set up this package for local development.
Install `uv <https://docs.astral.sh/uv/getting-started/installation/>`__.
Use Python 3.12 for development: the package supports newer versions as well, but the pre-commit
hooks and some of the locked development dependencies do not. uv can install Python 3.12 for you.

* Fork this repo on GitHub and clone your fork locally.
* Install the package with all dependencies, and the pre-commit hooks, which check the code style on every commit:

  .. code-block:: sh

      $ uv python install 3.12
      $ uv sync --locked --python 3.12 --group docs --extra numba
      $ uv run pre-commit install

  ``make install`` runs the sync command. Use ``uv lock`` after editing dependencies
  and commit the updated ``uv.lock``. The tests in isolated environments use
  ``tox-uv`` to install their dependencies independently of this lock.

* `Claim the issue`_ you want to work on, if there is one.
* Create a branch for local development:

  .. code-block:: sh

      $ git checkout -b name-of-your-bugfix-or-feature

* Make your changes and run the tests and the code style checks:

  .. code-block:: sh

      $ uv run pytest
      $ uv run pre-commit run --all-files

* Optionally run the tests in isolated environments with ``tox``. The environments are defined in ``pyproject.toml``:
  every supported Python version with and without Numba, the oldest supported NumPy version, and the documentation.
  GitHub Actions runs all of them, so running a single one is usually enough:

  .. code-block:: sh

      $ uv run tox -e py312
      $ uv run tox -e py312-numba
      $ uv run tox -e docs

* Commit your changes and push your branch to GitHub:

  .. code-block:: sh

      $ git add .
      $ git commit -m "Your detailed description of your changes."
      $ git push origin name-of-your-bugfix-or-feature

* Submit a pull request through the GitHub website.
  GitHub Actions then runs the tests against all supported versions of Python.

Before a pull request can be merged:

* It must meet the `Pull Request Requirements`_.
* All checks in GitHub Actions must pass.
* Notable changes must be documented in the changelog, see `Changelog, Issues and Future Work`_.
* Larger changes need an `Independent Code Review`_.


Pull Request Requirements
-------------------------

Reviewing takes time. These rules apply to every pull request, whether or not a coding agent was involved:

* Install the pre-commit hooks before your first commit (``uv run pre-commit install``) and do not bypass them,
  e.g. with ``git commit --no-verify``. ``uv run pre-commit run --all-files`` must pass.
* Run the full test suite (``uv run pytest``) on the final version of your changes
  and confirm this in the description of the pull request. Do not rely on GitHub Actions to find failures for you.
* Disclose the use of AI: state which tools you used and for what, or that you did not use any.
  Using AI is fine, but you are responsible for the changes and must be able to explain them.
* Only have one open pull request at a time, drafts included. Finish or close it before you open the next one.
  This does not apply to maintainers and Dependabot.

Fill in the pull request template, ``.github/pull_request_template.md``. Coding agents and tools which create
pull requests without it must copy it into the description. Pull requests which do not meet these requirements
may be closed without a review.


Changelog, Issues and Future Work
---------------------------------

* Document notable changes in the "Unreleased" section at the top of ``CHANGELOG.rst`` as part of the pull request.
  Do not add TODOs or ideas to it.
* Keep changelog entries small: one or two sentences about what changes for the users.
  Longer instructions, e.g. how to migrate or how to use a new feature, must go into the documentation (``docs/``).
  Link to them from the changelog entry if necessary.
* Changelog entries of external contributions name the contributor and link their pull request.
  Contributors add this credit to their entry themselves, and maintainers check it before merging.
  If a maintainer takes over a pull request, the original contributor is still credited.
  Use anonymous links (two underscores), since the same names can occur more than once:

  .. code-block:: rst

      * Restore ``num_ops`` when cached C evaluators are reused, instead of reporting 0.
        Contributed by `dorioku <https://github.com/dorioku>`__ in `#134 <https://github.com/jannikmi/multivar_horner/pull/134>`__.

* Concrete tasks and bugs are tracked as `Github Issues`_.
* The "Future work" section in the documentation (``docs/2_about.rst``) only lists ideas without a GitHub issue.
  Once an issue is created for an item, remove the item from the documentation.


Independent Code Review
-----------------------

Larger changes, e.g. new features, refactorings or changes to the algorithms or the public API,
need a fully independent code review done by a coding agent before they are merged:

* To avoid bias, the reviewing agent must not share any context with the implementation. Start it in a new session,
  also if a coding agent wrote the change. Do not continue or fork the session of the implementation.
* Only give it the repository including these guidelines, the changes and the description of the pull request or issue.
  Do not pass on the reasoning or conclusions from the implementation.
* The contributor is responsible for the review. If you do not have access to a coding agent,
  say so in the pull request and the maintainer will run it.
* Address the findings or explain in the pull request why they do not apply.
* Post a short summary of the findings and how they were addressed in the pull request.
* Substantial changes made after the review need another independent review.

The reviewer should judge the changes by the goals of this project: correct results, numerical stability
and evaluating polynomials with as few operations as possible. Check at least the following, but do not limit the review to it:

* Correctness, including edge cases
* Tests: do they cover the changes and would they fail without them?
* Public API: is it consistent, and are breaking changes intended and documented as such?
* Performance: the amount of operations, the setup time and the memory requirement
* Documentation and changelog: are they complete and up to date?


.. _benchmark figures:

Benchmark Figures
-----------------

The figures of the numerical error and the amount of operations in ``docs/_static/`` must be reproducible.
``scripts/numerical_stability.py`` describes how to generate them.
Update them before each release if the core code in ``multivar_horner/`` changed since the last release.
Check that the results described in ``docs/comparison.rst`` still match the figures.

The same applies to the figures and tables of the comparison with SymPy and NumPy.
``scripts/speed_comparison.py``, ``scripts/density_comparison.py``, ``scripts/numerical_comparison.py``
and ``scripts/time_to_first_result.py`` describe how to generate them. Check that the summary in the ``README.md`` still matches.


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
* Run ``uv lock`` and commit the updated ``uv.lock`` along with the release metadata.
* Run ``python scripts/validate_release.py`` to check that all release metadata is consistent.
  This check also runs in CI and must pass before a release is published.
* Merging the new version into ``master`` publishes it.
  Releases do not wait for the `macOS tests`_: GitHub is often short of macOS runners.


.. _macOS tests:

Testing on macOS
----------------

The tests only run on Linux automatically. GitHub often has no macOS runner available,
so the macOS tests are a separate workflow, ``.github/workflows/macos.yml``.
``.github/workflows/weekly.yml`` runs it and the build workflow every week,
and only fails if a job which got a runner has failed.
Start the macOS tests manually for other branches, for changes that could behave differently on macOS,
e.g. to the compilation of the C code.
Neither pull requests nor releases wait for them, because GitHub is short of macOS runners.

* On GitHub, open "Actions", select the "macos" workflow, click "Run workflow" and choose the branch to test.
  Alternatively use the GitHub CLI:

   .. code-block:: sh

       $ gh workflow run macos.yml --ref name-of-your-branch

* Starting the workflow requires write access to the repository. Without it, run the workflow in your fork
  (enable GitHub Actions there first), or run ``tox`` locally on a Mac.
* If the job is cancelled after about 15 minutes with the message "The job was not acquired by Runner",
  no runner was available and nothing has been tested. Use "Re-run failed jobs" to try again later.
* If the tests themselves failed, fix the problem.


.. _Github Issues: https://github.com/jannikmi/multivar_horner/issues
