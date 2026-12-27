import unittest

from src.ltm.web import _loopback_address


class WebServerBoundaryTests(unittest.TestCase):
    def test_ipv4_loopback_is_accepted(self):
        self.assertEqual(_loopback_address("127.0.0.1"), "127.0.0.1")

    def test_ipv6_loopback_is_accepted(self):
        self.assertEqual(_loopback_address("::1"), "::1")

    def test_non_loopback_interfaces_are_rejected(self):
        for address in ("0.0.0.0", "192.168.1.10", "8.8.8.8"):
            with self.subTest(address=address):
                with self.assertRaises(ValueError):
                    _loopback_address(address)

    def test_hostnames_are_rejected_to_avoid_ambiguous_binding(self):
        with self.assertRaises(ValueError):
            _loopback_address("localhost")


if __name__ == "__main__":
    unittest.main()
