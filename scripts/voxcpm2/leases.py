"""Per-client leases, updated only while the runtime management lock is held."""

from os import getppid
from secrets import token_hex
from voxlab.contracts import write_json


def stamp(proc):
    # Do not persist arguments (they may contain private text).
    return {k: proc.get(k) for k in ('pid', 'boot_id', 'created_ticks')}


def clients(saved, identity):
    active = {}
    for key, member in saved.get('leases', {}).items():
        current = identity(member['pid'])
        if current and current['command'] and stamp(current) == member:
            active[key] = member
    return active


def register(saved, owner, identity):
    if not owner:
        saved['persistent'] = True
    elif not saved.get('persistent'):
        parent = identity(getppid())
        if not parent or not parent['command']:
            raise RuntimeError('调用进程已退出，未占用引擎。')
        saved.setdefault('leases', {})[owner] = stamp(parent)


def new_record(owner, identity):
    saved = {'instance': token_hex(16), 'persistent': not owner, 'leases': {}}
    register(saved, owner, identity)
    return saved


def refresh(record, saved, args, identity):
    """Return True only if a temporary exit must retain the current engine."""
    if 'leases' not in saved:  # Previously started engine, require restart to adopt.
        return args.action == 'stop' and args.owner and args.owner != saved.get('owner')
    previous = saved['leases']
    saved['leases'] = clients(saved, identity)
    before = saved['persistent']
    if args.action == 'start':
        register(saved, args.owner, identity)
    if args.action == 'stop' and args.owner:
        saved['leases'].pop(args.owner, None)
    if saved['persistent'] != before or previous != saved['leases']:
        write_json(record, saved)
    return (
        args.action == 'stop'
        and args.owner
        and (saved['persistent'] or bool(saved['leases']) or args.owner not in previous)
    )
