import json
from pathlib import Path
import tempfile
import unittest

from auto_ingest.media_preview import MAX_BYTES, build_preview, digest, frames, manifest_for, run, PREVIEW


def fixture(path, count=20, size='320x240', audio=False, transform=None):
    args = ['-nostdin', '-v', 'error', '-f', 'lavfi', '-i', f'testsrc2=size={size}:rate=10']
    if audio:
        args += ['-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=8000']
    if transform:
        args += ['-vf', transform]
    args += ['-frames:v', str(count), '-c:v', 'libx264', '-crf', '0', '-pix_fmt', 'yuv420p', '-threads', '1', '-movflags', '+faststart']
    if audio:
        args += ['-t', '2', '-c:a', 'aac']
    run('ffmpeg', args + [str(path)])
    return path.read_bytes()


class ProducerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.source = fixture(cls.root / 'source.mp4')
        cls.manifest, cls.artifact = build_preview(cls.source)

    def test_actual_portrait_and_receipt(self):
        p = self.root / 'preview.mp4'
        p.write_bytes(self.artifact)
        self.assertEqual(len(frames(p, PREVIEW)), 108*192*3//2*20)
        plan = json.loads(self.manifest)['plan']
        self.assertEqual(plan['source'], {'sha256': digest(self.source), 'bytes': len(self.source)})
        self.assertEqual(plan['output'], {'sha256': digest(self.artifact), 'bytes': len(self.artifact)})
        self.assertEqual((plan['publication'], plan['privacy'], plan['rights']), ('HOLD', 'PENDING', 'UNVERIFIED'))
        self.assertEqual(self.manifest, manifest_for(self.source, self.artifact))

    def test_repeat_is_identical(self):
        self.assertEqual(build_preview(self.source), (self.manifest, self.artifact))

    def test_invalid_bytes_and_bounds(self):
        for data in (b'', b'not a movie', b'x'*(MAX_BYTES+1), bytearray(self.source)):
            with self.subTest(size=len(data)), self.assertRaises(ValueError):
                build_preview(data)

    def test_wrong_dimensions_and_frame_count(self):
        for name, n, size in (('short', 19, '320x240'), ('long', 21, '320x240'), ('shape', 20, '160x120')):
            with self.subTest(name=name), self.assertRaises(ValueError):
                build_preview(fixture(self.root / (name+'.mp4'), n, size))

    def test_extra_audio_refused(self):
        with self.assertRaises(ValueError):
            build_preview(fixture(self.root / 'audio.mp4', audio=True))
