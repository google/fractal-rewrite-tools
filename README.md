# Fractal Rewrite Tools

Standalone pure-Python (standard-library-only) command-line state harness
(`fractal_rewrite_cli`) for managing local SQLite dependency graphs, Tarjan
strongly connected components, bottom-up topological compilation tiers,
progressive two-pass code reviews, and differential test triage during
structured software migrations.

## Requirements

- Python >= 3.10 (with standard-library `sqlite3`)

## Installation

```bash
uv tool install git+https://github.com/google/fractal-rewrite-tools
```

Or with `pip`:

```bash
python3 -m pip install --user git+https://github.com/google/fractal-rewrite-tools
```

## Usage

```bash
fractal_rewrite_cli --help
```

## Security

To report a security issue, please visit <https://g.co/vulnz>. We use
<https://g.co/vulnz> for intake and triage. Note that this repository is an
experimental command-line utility and is not eligible for monetary rewards under
the Google Open Source Software Vulnerability Rewards Program (OSS VRP).

## Disclaimer

This is not an officially supported Google product. This project is not
eligible for the [Google Open Source Software Vulnerability Rewards
Program](https://bughunters.google.com/open-source-security).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
