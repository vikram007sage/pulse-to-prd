import unittest
from unittest.mock import patch
from api.pulse import store_rows

class TestListing(unittest.TestCase):
    @patch("api.pulse.fetch_play_store_india_reviews",return_value=[])
    def test_store_link(self,fetch):
        store_rows("https://play.google.com/store/apps/details?id=com.example.notes")
        fetch.assert_called_once_with("com.example.notes","com.example.notes",count=150)
        for url in ["http://play.google.com/store/apps/details?id=com.example.notes",
                    "https://example.org/store/apps/details?id=com.example.notes",
                    "https://play.google.com/store/apps/details"]:
            with self.assertRaises(ValueError):
                store_rows(url)
        self.assertEqual(fetch.call_count,1)
