# Data notice

This notice covers every copy of OECD data distributed by this project:

- the files in [`data/`](data/): country input-output tables derived from the OECD Inter-Country Input-Output (ICIO) 2021 release, distributed as Python pickle files. Earlier versions of these files were taken from the OECD national Input-Output Tables, 2021 edition (now archived as `DF_IOTS_2021`); see [`data/README.md`](data/README.md);
- the tables attached to this repository's GitHub releases (`data-oecd-icio-2021-*`, `data-oecd-icio-2025-*`), which the package downloads on demand: the same 2021 tables, and tables derived from the OECD ICIO 2025 release, distributed as NumPy `.npz` files.

All of them are total intermediate use by country, industry and year, computed from the OECD files as described in `network_generator/oecd_icio`, with the source files' checksums recorded in each release's `MANIFEST.json`.

## Applicable terms

The MIT License in [`LICENSE`](LICENSE) applies to the original software in this repository. It does not replace, modify, or extend the terms that apply to the OECD data.

Use of the OECD data is subject to the [OECD Terms & Conditions](https://www.oecd.org/en/about/terms-conditions.html), including the section on Data. The OECD's [Open Access Policy](https://www.oecd.org/en/about/oecd-open-by-default-policy.html) explains the distinction between open-access written content and data. These pages may be updated by the OECD; users should consult the current versions before reusing or redistributing the data.

OECD data may be available for public use, but individual datasets may have additional restrictions or may include material owned by third parties. Users are responsible for checking the source dataset's metadata and securing any permissions required for their intended use. The OECD does not represent or warrant that it owns or controls all rights in all data.

## Attribution

When using these data, acknowledge the OECD as the source and identify the ICIO release and any transformations performed. For example:

> Input-output data: OECD Inter-Country Input-Output (ICIO) 2021 release (or 2025 release), downloaded from the OECD. The repository authors aggregated the source tables to total intermediate use by country and converted them to Python pickle and NumPy formats.

This attribution is provided as a practical citation template and does not supersede the applicable OECD terms or source-specific requirements.

## No endorsement

Use of the data or this repository does not imply sponsorship, approval, or endorsement by the OECD. The OECD name, logo, and branding may not be used without the permissions required by the OECD.

## Scope and disclaimer

The repository authors are responsible only for the way the source tables were packaged and used in this project. No warranty is made about the completeness, accuracy, currency, provenance, or fitness for a particular purpose of the data files. Users should validate the files and consult the original OECD source and metadata for authoritative information.

See [`data/README.md`](data/README.md) for the file format and loading details.
