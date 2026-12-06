import unittest

from src.data.india_stock_universe import (
    INDIA_PPO_SYMBOLS,
    INDIA_STOCK_UNIVERSE,
    india_stock_universe_symbols,
    validate_india_stock_universe,
)


class IndiaStockUniverseTests(unittest.TestCase):
    def test_selected_six_stock_universe_has_requested_symbols_and_names(self):
        universe = validate_india_stock_universe()
        symbols = tuple(entry.nse_symbol for entry in universe)

        self.assertEqual(symbols, INDIA_PPO_SYMBOLS)
        self.assertEqual(len(universe), 6)
        self.assertEqual(
            tuple(entry.company_name for entry in universe),
            (
                "Reliance Industries",
                "Tata Consultancy Services",
                "Infosys",
                "HDFC Bank",
                "ICICI Bank",
                "State Bank of India",
            ),
        )
        self.assertTrue(all(entry.instrument_type == "stock" for entry in universe))

    def test_banking_sector_returns_the_three_selected_banks(self):
        symbols = india_stock_universe_symbols("Banking")
        self.assertEqual(
            symbols,
            ("HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS"),
        )

    def test_universe_metadata_does_not_claim_live_mapping_verification(self):
        universe = validate_india_stock_universe()
        self.assertEqual(len(universe), len(set(entry.nse_symbol for entry in universe)))
        self.assertEqual(INDIA_STOCK_UNIVERSE, universe)
        self.assertEqual(
            INDIA_STOCK_UNIVERSE[0].instrument_metadata["listing_status"],
            "listing-date-not-verified",
        )


if __name__ == "__main__":
    unittest.main()
