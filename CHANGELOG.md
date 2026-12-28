# Changelog

All notable changes to EvoLite.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `evolite.load_model` opens an ONNX model, or says clearly why it can't.

## [0.0.8] - 2026-12-27

### Added

- `README.md`, with badges, installation instructions, links to the documentation and contributing guide, and a citation.
- `CITATION.cff`, so you can cite EvoLite in your work.
- `CONTRIBUTING.md`, with instructions for contributing to EvoLite.
- Issue templates for bug reports, feature requests and questions.

## [0.0.7] - 2026-12-16

### Added

- Type checking with mypy in strict mode.
- Added GitHub releases to CI with release notes generated from the CHANGELOG.md file.

### Security

- All GitHub Actions pinned to commit hashes, as recommended by [astral](https://github.com/astral-sh) since [v8.0.0](https://github.com/astral-sh/setup-uv/releases/tag/v8.0.0).

## [0.0.6] - 2026-12-15

### Added

- Documentation site, published with each release.

## [0.0.5] - 2026-12-15

### Added

- First release: the package skeleton, CI on Linux, Windows and macOS, and the release pipeline.
