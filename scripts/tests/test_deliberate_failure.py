import unittest


class DeliberateFailure(unittest.TestCase):
    def test_fails(self):
        self.fail("deliberate: proves that CI goes red")
