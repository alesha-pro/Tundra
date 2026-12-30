"""The Server header has no leading or trailing space: strict HTTP libraries (h11, under uvicorn) refuse to forward such
a value, so a proxy that passes it on (LiteLLM) fails every reply.

    python -m serve.test_server_header
"""
import unittest

import serve.server as server
from strata_control import brand_names as brand


class ServerHeader(unittest.TestCase):
    def test_no_surrounding_space(self):
        H = server.make_handler(None)
        self.assertEqual(H.version_string(H.__new__(H)), brand.CLI_PROG)


if __name__ == "__main__":
    unittest.main()
