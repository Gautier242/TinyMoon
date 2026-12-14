"""Import the WARG files from the official shares of the LuSNAR authors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from http.client import HTTPException
import io
import json
from pathlib import Path
from threading import Lock
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZipFile


PROJECT = Path(__file__).resolve().parents[1]
SOURCE_URL = 'https://pan.cstcloud.cn'
# Share codes published at https://luoxubo.github.io/LuSNAR-dataset/#download
LUSNAR = ('2Ie7D5PSLU', 'fjZt')
BEV = ('ZzPLzrkTEc', 'jtk0')
LOG_LOCK = Lock()


def log(message):
    with LOG_LOCK:
        print(message, flush=True)


def make_url(route, share, **options):
    identifier, code = share
    return f'{SOURCE_URL}/s/api/{route}?{urlencode(dict(shareId=identifier, password=code, **options))}'


def catalog(route, share, **options):
    with urlopen(make_url(route, share, **options), timeout=30) as response:
        data = json.load(response)
    if data.get('stat') != 'OK':
        raise SystemExit(f'CSTCloud catalog unavailable: {data.get("stat")}')
    return data


def files(obj):
    if isinstance(obj, list):
        for element in obj:
            yield from files(element)
    elif isinstance(obj, dict):
        if 'fid' in obj and 'name' in obj:
            yield obj
        for key, value in obj.items():
            if key not in ('auth', 'userInfo'):
                yield from files(value)


class RemoteZip(io.RawIOBase):
    def __init__(self, url, image_size):
        self.url, self.image_size = url, image_size
        self.position = 0
        self.cache_start = 0
        self.cache = b''

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = offset + (0 if whence == 0 else self.position if whence == 1 else self.image_size)
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        remaining = self.image_size - self.position
        size = remaining if size < 0 else min(size, remaining)
        if size <= 0:
            return b''
        if size > 16 * 1024**2:
            raise OSError('Partial read too large. Use the full-archive import.')
        offset = self.position - self.cache_start
        if 0 <= offset and offset + size <= len(self.cache):
            self.position += size
            return self.cache[offset:offset + size]
        length = min(max(size, 64 * 1024), remaining)
        bound = self.position + length - 1
        request = Request(self.url, headers={'Range': f'bytes={self.position}-{bound}'})
        with urlopen(request, timeout=45) as response:
            if response.status != 206 or response.headers.get('Content-Range') != f'bytes {self.position}-{bound}/{self.image_size}':
                raise OSError('Unexpected ZIP range in the CSTCloud response.')
            records = response.read(length)
            if response.geturl().startswith('https://'):
                self.url = response.geturl()
        if len(records) != length:
            raise OSError('Incomplete ZIP read.')
        self.cache_start, self.cache = self.position, records
        self.position += size
        return records[:size]


def complete_archive(zip_url, meta, directory):
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / meta['name']
    image_size = int(meta['size'])
    if file.is_file():
        if file.stat().st_size != image_size:
            raise OSError(f'Wrong size for {file}.')
        return file
    partial = file.with_suffix('.zip.part')
    received = partial.stat().st_size if partial.is_file() else 0
    if received > image_size:
        raise OSError(f'Partial archive too large: {partial}.')
    url = zip_url
    errors = 0
    interval = 16 * 1024**2
    next_read = received + interval
    log(f'{file.name} · {received / 1e9:.2f}/{image_size / 1e9:.2f} GB')
    with partial.open('ab') as stream:
        while received < image_size:
            start = received
            bound = min(image_size, received + 64 * 1024**2) - 1
            request = Request(url, headers={'Range': f'bytes={received}-{bound}'})
            try:
                with urlopen(request, timeout=45) as response:
                    span = response.headers.get('Content-Range')
                    if response.status != 206 or span != f'bytes {received}-{bound}/{image_size}':
                        raise OSError(f'Unexpected range: HTTP {response.status}, {span}.')
                    while received <= bound:
                        block = response.read(min(1024**2, bound + 1 - received))
                        if not block:
                            raise OSError('Connection closed before the end of the block.')
                        stream.write(block)
                        received += len(block)
                        if received >= next_read or received == image_size:
                            log(f'{file.name} · {received / 1e9:.2f}/{image_size / 1e9:.2f} GB')
                            next_read = received + interval
                    url = response.geturl()
            except (OSError, HTTPException) as exc:
                errors = 1 if received > start else errors + 1
                if errors >= 10:
                    raise OSError(f'Download interrupted at {received} bytes for {file.name}.') from exc
                url = zip_url
                log(f'{file.name} · resuming at {received} bytes after {exc}')
                sleep(min(10 * errors, 90))
                continue
            errors = 0
    partial.rename(file)
    log(f'Archive downloaded: {file}')
    return file


def extract(archive, matches, directory):
    for input_data, target in matches.items():
        info = archive.getinfo(input_data)
        destination = directory / target
        if destination.is_file():
            if destination.stat().st_size != info.file_size:
                raise OSError(f'Local file with a different size: {destination}.')
            continue
        records = archive.read(input_data)
        signature = b'\x89PNG\r\n\x1a\n' if destination.suffix == '.png' else b'Pf'
        if not records.startswith(signature):
            raise OSError(f'Unexpected format in the archive: {input_data}.')
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + '.part')
        temporary.write_bytes(records)
        temporary.rename(destination)


def import_scene(args, archive_directory):
    raw = PROJECT / 'warg/data/LuSNAR/raw_data'
    root = catalog('shareGetInfo', LUSNAR)['share']['fileInfo']
    data = catalog('shareDirList', LUSNAR, fid=root['fid'])
    scenes = {item['name']: item for item in files(data)}
    dem = catalog('shareGetInfo', BEV)['share']['fileInfo']
    dem_url = make_url('shareDownload', BEV, fid=dem['fid'])
    names = [f'Moon_{number}' for number in dict.fromkeys(args.scenes)]
    with ZipFile(RemoteZip(dem_url, int(dem['size']))) as views, ThreadPoolExecutor(max_workers=args.downloads) as pool:
        archives = {}
        for name in names:
            meta = scenes[f'{name}.zip']
            scene_url = make_url('shareDownload', LUSNAR, fid=meta['fid'])
            archives[name] = (pool.submit(complete_archive, scene_url, meta, archive_directory)
                             if args.full else RemoteZip(scene_url, int(meta['size'])))
        failures = []
        for name, source in archives.items():
            log(f'Importing: {name}')
            directory = raw / name
            with (directory / 'pairs.txt').open(newline='', encoding='utf-8') as stream:
                pairs = list(csv.DictReader(stream))[:args.pairs]
            rover_images = {row['rover_timestamp'] for row in pairs}
            satellite_images = {row['sat_timestamp'] for row in pairs}
            images = {f'{name}/image0/color/{key}.png': f'left_images/{key}.png' for key in sorted(rover_images)}
            depths = {f'{name}/image0/depth/{key}.pfm': f'depths/{key}.pfm' for key in sorted(rover_images)}
            bev = {f'DEM/{name}/mav0/cam0/scene/{key}.png': f'sat_images/{key}.png' for key in sorted(satellite_images)}
            if args.full:
                try:
                    source = source.result()
                except OSError as exc:
                    failures.append(name)
                    log(f'{name} · {exc}')
                    continue
            with ZipFile(source) as archive:
                for input_data in images | depths:
                    archive.getinfo(input_data)
                for input_data in bev:
                    views.getinfo(input_data)
                extract(archive, images | depths, directory)
                extract(views, bev, directory)
            log(f'{name} · {len(pairs)} pairs, {len(satellite_images)} top-down views imported.')
        if failures:
            raise SystemExit(f'Archives to retry: {", ".join(failures)}')


def main():
    parser = argparse.ArgumentParser(description='Import the official rover images, PFM files and top-down views for WARG.')
    parser.add_argument('--scenes', type=int, nargs='+', choices=range(1, 10), required=True)
    parser.add_argument('--downloads', dest='downloads', type=int, choices=range(1, 4), default=1,
                        help='Maximum number of archives downloaded at once with --full.')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pairs', dest='pairs', type=int, help='Fetch the first pairs of each scene without the full ZIP files.')
    mode.add_argument('--full', dest='full', action='store_true', help='Download the scene ZIP files and import all WARG pairs.')
    args = parser.parse_args()
    if args.pairs is not None and args.pairs <= 0:
        parser.error('--pairs must be a positive integer.')

    archive_directory = PROJECT / 'data/lusnar/archives'
    archive_directory.mkdir(parents=True, exist_ok=True)
    with (archive_directory / '.import.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A LuSNAR import is already running.') from None
        import_scene(args, archive_directory)


if __name__ == '__main__':
    main()
