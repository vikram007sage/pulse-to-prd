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

    def test_paraphrases_and_controls(self):
        from api.pulse import analyze
        for query,positive,negative in [
            ("verification code not received","I did not get my one-time code.","The verification code arrived immediately."),
            ("OTP not received","OTP never arrived.","OTP received instantly."),
            ("video playback glitches","The picture keeps stuttering when a clip plays.","Video looks good.")
        ]:
            result=analyze({"query":query,"text":f"1 {positive}\n5 {negative}"})
            self.assertEqual([h["review_text"] for h in result["hits"]],[positive])
