"""Project paths and per-user secrets, independent of any robot installation."""
import os
from pathlib import Path
import secrets

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path.home() / '.local/share/voxcpm2-lab'
STATE = RUNTIME / 'state'
MODEL = ROOT / 'models/VoxCPM2'
PORT = 18191
UPSTREAM = f'http://127.0.0.1:{PORT}'


def local_secret(name: str, *, create=False) -> str:
    if name not in {'inference', 'gateway'}:
        raise ValueError('Invalid credential name')
    path = STATE / (name + '.key')
    if RUNTIME.resolve() != RUNTIME or STATE.resolve() != STATE or STATE.stat().st_uid != os.getuid():
        raise RuntimeError('Unexpected runtime location')
    if create:
        try:
            with path.open('x', encoding='ascii') as fh:
                os.fchmod(fh.fileno(), 0o600)
                fh.write(secrets.token_hex(32))
        except FileExistsError:
            pass
    if not path.exists():
        return ''
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise RuntimeError('Unsafe key file')
    key = path.read_text(encoding='ascii')
    if len(key) != 64 or not all(c in '0123456789abcdef' for c in key):
        raise RuntimeError('Invalid key file')
    return key
