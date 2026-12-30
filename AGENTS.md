Read and follow [CONTRIBUTING.rst](CONTRIBUTING.rst) before changing anything.
The most important rules, which apply to every pull request:

* Claim the GitHub issue you work on before changing any code. Do not start if somebody else is working on it,
  or if it has the label "open question". See "Claim the Issue" and "Open Questions" in the guidelines.
* Do not open a pull request if the person you are working for already has an open one in this repository, drafts included.
  This does not apply to maintainers.
* Install the pre-commit hooks before the first commit (`poetry run pre-commit install`) and never bypass them,
  e.g. with `--no-verify`. `poetry run pre-commit run --all-files` must pass.
* Run the full test suite (`poetry run pytest`) on the final version of the changes.
  Only state that it passes if you ran it. If you could not run it, say so.
* Fill in [the pull request template](.github/pull_request_template.md). If you create the pull request with the API or
  the GitHub CLI, copy the template into the description. State which AI tools were used and for what.

Pull requests which do not meet the requirements may be closed without a review.

Open pull requests as drafts. Mark a pull request as ready for review yourself as soon as all checks in GitHub Actions
have passed for the latest commit and, if the change needs one, the independent code review is finished and its findings
are addressed, see "Independent Code Review" in the guidelines.
