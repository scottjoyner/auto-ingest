"""Opt-in offline Media Command preview producer for bounded trusted fixtures.

No live ingestion, network, publication or untrusted-media sandbox.
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

MAX_BYTES = 2 * 1024 * 1024
FRAMES = 20
RATE = 10
SOURCE = (320, 240)
PREVIEW = (108, 192)
CROP = (106, 24)
RECIPE = 'portrait-center-yuv420p-lossless-v1'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(data):
    if type(data) is not bytes or not 1 <= len(data) <= MAX_BYTES:
        raise ValueError('bounded immutable MP4 bytes required')
    return data


def canonical(record):
    return json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def manifest_for(source, artifact):
    checked(source)
    checked(artifact)
    plan = {'schema': 1, 'recipe': RECIPE, 'source': {'sha256': digest(source), 'bytes': len(source)},
            'output': {'sha256': digest(artifact), 'bytes': len(artifact)},
            'width': PREVIEW[0], 'height': PREVIEW[1], 'fps': RATE, 'frames': FRAMES,
            'publication': 'HOLD', 'privacy': 'PENDING', 'rights': 'UNVERIFIED'}
    return canonical({'plan': plan, 'handoff_id': digest(canonical(plan))})


def run(tool, args):
    executable = shutil.which(tool, path='/usr/bin:/bin')
    if executable is None:
        raise RuntimeError('required local media tool missing')
    p = subprocess.run([executable, *args], stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=15, env={'LC_ALL': 'C', 'PATH': '/usr/bin:/bin'})
    if p.returncode != 0 or p.stderr:
        raise ValueError('media tool rejected fixture')
    return p.stdout


def frames(path, dimensions):
    """Decode up to one extra frame and enforce the exact fixture contract."""
    w, h = dimensions
    info = json.loads(run('ffprobe', ['-v', 'error', '-protocol_whitelist', 'file,pipe',
        '-show_entries', 'stream=codec_type,codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames',
        '-of', 'json', str(path)]))
    if info.get('streams') != [{'codec_name': 'h264', 'codec_type': 'video', 'width': w,
            'height': h, 'pix_fmt': 'yuv420p', 'avg_frame_rate': '10/1', 'nb_frames': str(FRAMES)}]:
        raise ValueError('unexpected video stream contract')
    raw = run('ffmpeg', ['-nostdin', '-v', 'error', '-xerror', '-threads', '1',
        '-protocol_whitelist', 'file,pipe', '-i', str(path), '-map', '0:v:0', '-an', '-sn', '-dn',
        '-frames:v', str(FRAMES+1), '-pix_fmt', 'yuv420p', '-threads', '1', '-f', 'rawvideo', 'pipe:1'])
    if len(raw) != w*h*3//2*FRAMES:
        raise ValueError('unexpected decoded frame count')
    return raw


def build_preview(source):
    """Return canonical manifest and lossless portrait MP4, without publishing."""
    checked(source)
    with tempfile.TemporaryDirectory() as tmp:
        original = Path(tmp) / 'source.mp4'
        target = Path(tmp) / 'preview.mp4'
        original.write_bytes(source)
        frames(original, SOURCE)
        run('ffmpeg', ['-nostdin', '-v', 'error', '-xerror', '-threads', '1', '-filter_threads', '1',
            '-protocol_whitelist', 'file,pipe', '-i', str(original), '-map', '0:v:0', '-an', '-sn', '-dn',
            '-vf', 'crop=108:192:106:24', '-frames:v', str(FRAMES), '-c:v', 'libx264', '-crf', '0',
            '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', '-threads', '1', '-map_metadata', '-1',
            '-map_chapters', '-1', '-movflags', '+faststart', '-fs', str(MAX_BYTES), str(target)])
        if not 1 <= target.stat().st_size <= MAX_BYTES:
            raise ValueError('preview size exceeds fixture budget')
        artifact = checked(target.read_bytes())
        frames(target, PREVIEW)
    return manifest_for(source, artifact), artifact
