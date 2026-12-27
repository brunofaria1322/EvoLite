# Contributing

Thanks for helping!
Bug reports, feature requests, questions and ideas are all welcome.

## AI policy

You can use AI tools, but you are responsible for everything you submit.

- **Use your own words** in issues, pull requests and replies. Don't paste AI answers.
- **Understand your change** well enough to explain it yourself.
- **No autonomous agents.** A person must review and understand the work before it is submitted.
- **Translating with AI:** write in your own language and put the translation below it in a quote block.

Issues and pull requests that don't follow this may be closed.

## Start with an issue

Please **open an issue before you write any code**, and wait for a maintainer to agree to the change. A bug may already be fixed, or an idea may not fit the project, and we don't want you to spend time on work we can't merge. Pull requests without an agreed issue may be closed.

First check the [existing issues](https://github.com/brunofaria1322/EvoLite/issues?q=is%3Aissue), open and closed. If yours isn't there, [open a new one](https://github.com/brunofaria1322/EvoLite/issues/new/choose).

If you already have a solution in mind, describe it in the issue.

## Set up the project

You need [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
uv installs Python and everything else.

[Fork the repository](https://github.com/brunofaria1322/EvoLite/fork), then:

```bash
git clone https://github.com/YOUR-USERNAME/EvoLite.git
cd EvoLite
uv sync
git switch -c task/short-name
```

## Make your change

- Add a test for every bug you fix and every behaviour you add.
- Add type hints to every function.
- Add a line under `[Unreleased]` in `CHANGELOG.md`.
- Don't add dependencies, unless you have a very good reason or the maintainer agrees.

Before you push, run all the checks:

```bash
uv run poe check
```

These two commands fix most formatting and style errors:

```bash
uv run ruff check --fix
uv run ruff format
```

To see the docs while you edit them, run this and open <http://localhost:8000>:

```bash
uv run --group docs zensical serve
```

## Open a pull request

- Keep it to one change.
- Write a title that says what the change does, such as "Fix crash on empty models". It becomes the commit message on `main`.
- Start the description with `Closes #123`, using the issue's number. Then say what changed, why, and how you checked it.

The same checks run on your pull request, with the tests on Linux, Windows and macOS. They must pass before it can be merged.

By contributing, you agree that your work is released under the project's [MIT license](LICENSE).
