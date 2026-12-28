import unittest

import pandas as pd

from paper.scripts.diagnostics_latex_table import diagnostics_to_latextable


class DiagnosticsLatexTableTests(unittest.TestCase):
    def test_iot_rmse_after_tls_when_used_as_split_metric(self):
        diagnostics = pd.DataFrame(
            [
                {"Metric": "Global clustering", "Value": 0.1, "Empirical": 0.2},
                {
                    "Metric": "IOT RMSE (100 MUSD)",
                    "Value": "3.69e-06",
                    "Empirical": None,
                },
                {"Metric": "TLS: ki-ko", "Value": 0.491, "Empirical": 0.7},
            ]
        )

        latex = diagnostics_to_latextable(
            diagnostics,
            split_after_metric="IOT RMSE (100 MUSD)",
        )

        tls_row = r"TLS: $k^{\mathrm{in}}\sim k^{\mathrm{out}}$"
        self.assertLess(latex.index(tls_row), latex.index("IOT RMSE (100 MUSD)"))
        self.assertIn(
            r"IOT RMSE (100 MUSD) & 3.69e-06 &  & W \\",
            latex,
        )


if __name__ == "__main__":
    unittest.main()
