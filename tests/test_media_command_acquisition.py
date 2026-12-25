import hashlib
import struct
import unittest

from media_command_acquisition import encode_acquisition


class AcquisitionProducerTests(unittest.TestCase):
    def test_exact_wire(self):
        source = b'P5\n1 1\n255\n\x80'
        digest = hashlib.sha256(source).digest()
        self.assertEqual(encode_acquisition('pgm', source, expected_sha256=digest.hex()),
                         b'MC-ACQUIRE-V1\x00P' + struct.pack('>I', len(source)) + digest + source)

    def test_bad_pin_or_input(self):
        data = b'x' * 46
        for kind, source, pin in [('mp3', data, '0'*64), ('wav', bytearray(data), '0'*64),
                                  ('wav', data, '0'*64), ('wav', data, None),
                                  ('wav', data, 'A'*64), ('pgm', b'x'*11, '0'*64),
                                  ('wav', b'x'*4141, '0'*64)]:
            with self.subTest(kind=kind, pin=pin), self.assertRaises(ValueError):
                encode_acquisition(kind, source, expected_sha256=pin)

    def test_maximum_and_determinism(self):
        source = b'x' * 4140
        pin = hashlib.sha256(source).hexdigest()
        a = encode_acquisition('wav', source, expected_sha256=pin)
        self.assertEqual(a, encode_acquisition('wav', source, expected_sha256=pin))
        self.assertTrue(a.endswith(source))
