# OECD input-output tables

This directory contains country-level input-output tables used by the project. The tables are derived from the [OECD Inter-Country Input-Output (ICIO) 2021 release](https://www.oecd.org/en/topics/sub-issues/input-output-tables.html) and are stored as Python pickle files.

## Files

Each file is named `{COUNTRY_CODE}.pkl`, where `{COUNTRY_CODE}` is the country or economy code used by the project, for example `HUN.pkl` or `BEL.pkl`. The repository currently includes files for the country and economy codes present in this directory.

Each pickle is expected to contain a mapping of years to square industry-by-industry input-output matrices. Values are in millions of US dollars unless otherwise specified by the source data. The loader applies the configured monetary-unit scaling when the table is used by the network generator.

The default configuration loads Hungary (`HUN`) for 2015. To use another table or year, update `country_code` and `year` in `conf/network/default.yaml`, or pass those values through `NetworkConfig`.

## Loading

The project loads these files through `network_generator.data_iot.load_input_output_table`:

```python
from network_generator.data_iot import load_input_output_table

input_output_tensor, input_output_array, num_industries = load_input_output_table(
    data_path="data",
    country_code="HUN",
    year=2015,
    monetary_unit=1.0e8,
)
```

The exact function arguments and scaling behavior are defined by the current implementation and configuration.

## Provenance and rebuilding

The tables are built by `network_generator.oecd_icio` from the OECD ICIO 2021 CSVs, whose per-year checksums are pinned in `network_generator/oecd_icio/releases.yaml`. Each table is total intermediate use (inputs from every supplier country, domestic and imported), with China's and Mexico's processing-trade splits summed into CHN and MEX, and cells rounded to 0.1 million USD. [`MANIFEST.json`](MANIFEST.json) records the source checksums, the industry order and the checksum of every file here. To rebuild or check them, see "Rebuilding the tables from the OECD source" in the [main README](../README.md).

Earlier versions of these files (up to commit `8817d55`) were OECD's national Input-Output Tables, 2021 edition, variable "Total" (`IOTS_2021`, `TTL`), as published by the OECD with values rounded to 0.1 million USD. That dataset is now archived on the OECD Data Explorer as `DF_IOTS_2021` (agency `OECD`, archive tenant), and the old `stats.oecd.org` SDMX endpoint redirects there. A check against an export of the archived dataset for Germany, Hungary and Turkey, 1995–2015, found all 63 earlier tables identical to OECD's published values. The current tables, built from the ICIO 2021 files, are the same quantity: across all countries and years, 1,485 of 1,536 tables are identical to the earlier ones, and 51 cells out of 3.1 million differ by one rounding step (0.1 million USD) where OECD's rounding of a tie went the other way. The earlier `TUN.pkl` and `VNM.pkl` held no tables; they now do.

## Terms and attribution

The MIT License at the repository root covers the project software, not these data files. Data use is governed by the [OECD Terms & Conditions](https://www.oecd.org/en/about/terms-conditions.html), including its provisions concerning Data, and the [OECD Open Access Policy](https://www.oecd.org/en/about/oecd-open-by-default-policy.html). Check the original source metadata for third-party ownership, additional restrictions, and any source-specific citation requirements before reusing or redistributing a table.

Please cite the OECD ICIO 2021 release and state that the source tables were converted to Python pickle format for this repository. Use of the data or project does not imply OECD endorsement.

See [`../DATA_NOTICE.md`](../DATA_NOTICE.md) for the full data notice.
